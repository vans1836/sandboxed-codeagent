"""Command line.

    codeagent build "a to-do list app"   build mode: plan, build, re-run, review, retry
    codeagent run tasks/lru-cache        task mode: graded by the task's own tests
    codeagent demo [build|fix]           scripted model, real sandbox: free
    codeagent doctor | cleanup | build-image
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from rich.console import Console

from .config import AgentLimits, ModelConfig, RunConfig, SandboxLimits
from .console import ConsoleReporter
from .sandbox import DockerSandbox, SandboxError, cleanup_containers, ensure_image, image_tag
from .task import Task

console = Console(highlight=False)
D_SB, D_AG, D_MO = SandboxLimits(), AgentLimits(), ModelConfig()


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="codeagent", description="Autonomous, self-correcting coding agent in a sandbox.")
    sub = p.add_subparsers(dest="cmd", required=True)

    bld = sub.add_parser("build", help="build something from a prompt: plan, build, re-run, review, retry")
    bld.add_argument("prompt", nargs="+", help='what to build, e.g. "a to-do list app with a JSON file"')
    bld.add_argument("--open", action="store_true", help="open image outputs (such as charts) when done (macOS)")
    _run_options(bld)

    r = sub.add_parser("run", help="run the agent on a task directory graded by its tests")
    r.add_argument("task", nargs="?", help="task directory containing task.md (and usually tests/)")
    r.add_argument("--prompt", help="a free-form request instead of a task directory (same as `codeagent build`)")
    _run_options(r)

    b = sub.add_parser("build-image", help="build the sandbox Docker image")
    b.add_argument("--force", action="store_true")
    d = sub.add_parser("demo", help="replay a scripted model through the real sandbox: no API key, no cost")
    d.add_argument("which", nargs="?", default="build", choices=["build", "fix"],
                   help="build: a to-do app from a prompt (default). fix: a bug-fix task with tests")
    sub.add_parser("cleanup", help="remove sandbox containers left by an interrupted run")
    sub.add_parser("doctor", help="check that Docker and credentials are ready")
    return p


def _run_options(r: argparse.ArgumentParser) -> None:
    m = r.add_argument_group("model")
    m.add_argument("--model", default=D_MO.model)
    m.add_argument("--effort", default=D_MO.effort, choices=["low", "medium", "high", "xhigh", "max"])
    m.add_argument("--task-budget", type=int, default=None, metavar="TOKENS",
                   help="beta: tell the model its token budget per turn (minimum 20000)")
    m.add_argument("--no-fallbacks", action="store_true", help="disable the server-side fallback model")

    a = r.add_argument_group("agent limits")
    a.add_argument("--max-attempts", type=int, default=D_AG.max_attempts)
    a.add_argument("--max-steps", type=int, default=D_AG.max_steps_per_attempt, help="model turns per attempt")
    a.add_argument("--verify-rounds", type=int, default=D_AG.max_verify_rounds_per_attempt)
    a.add_argument("--attempt-timeout", type=float, default=D_AG.attempt_timeout_s, metavar="SECONDS")
    a.add_argument("--max-cost", type=float, default=D_AG.max_cost_usd, metavar="USD")

    s = r.add_argument_group("sandbox limits")
    s.add_argument("--cmd-timeout", type=float, default=D_SB.command_timeout_s, metavar="SECONDS")
    s.add_argument("--memory", default=D_SB.memory)
    s.add_argument("--cpus", type=float, default=D_SB.cpus)
    s.add_argument("--pids", type=int, default=D_SB.pids)
    s.add_argument("--network", default=D_SB.network, choices=["none", "bridge"])
    s.add_argument("--runtime", default=None, help="container runtime, e.g. runsc for gVisor")

    o = r.add_argument_group("output")
    o.add_argument("--runs-dir", default="runs")
    o.add_argument("--quiet", action="store_true", help="do not stream the model's output")
    o.add_argument("--no-thinking", action="store_true", help="hide the model's thinking summaries")
    o.add_argument("--verbose", action="store_true", help="show tokens and cost after every model call")


def _have_credentials() -> bool:
    if any(os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")):
        return True
    return (Path.home() / ".config" / "anthropic").is_dir()  # profile stored by `ant auth login`


def _docker_ok() -> bool:
    return bool(shutil.which("docker")) and subprocess.run(["docker", "info"], capture_output=True).returncode == 0


def cmd_run(args) -> int:
    if args.cmd == "build":
        task = Task.from_prompt(" ".join(args.prompt))
    elif bool(args.task) == bool(args.prompt):
        console.print("Give either a task directory or --prompt, not both.", style="red")
        return 2
    else:
        task = Task.load(args.task) if args.task else Task.from_prompt(args.prompt)
    cfg = RunConfig(
        sandbox=SandboxLimits(cpus=args.cpus, memory=args.memory, pids=args.pids, network=args.network,
                              command_timeout_s=args.cmd_timeout, runtime=args.runtime),
        agent=AgentLimits(max_attempts=args.max_attempts, max_steps_per_attempt=args.max_steps,
                          max_verify_rounds_per_attempt=args.verify_rounds,
                          attempt_timeout_s=args.attempt_timeout, max_cost_usd=args.max_cost),
        model=ModelConfig(model=args.model, effort=args.effort, task_budget_tokens=args.task_budget,
                          use_fallbacks=not args.no_fallbacks),
        runs_dir=args.runs_dir,
    )
    if not _have_credentials():
        console.print("No Claude API credentials found. Run `ant auth login` (or set ANTHROPIC_API_KEY), then retry.",
                      style="red")
        return 2
    if not _docker_ok():
        console.print("Docker is not running. Start Docker Desktop, then retry.", style="red")
        return 2

    from .llm import ClaudeClient  # imported here so `doctor` works even without the SDK configured
    from .orchestrator import Orchestrator

    try:
        with console.status("Preparing the sandbox image (the first run builds it, a few minutes)..."):
            image = ensure_image()
    except SandboxError as e:
        console.print(str(e), style="red")
        return 2

    reporter = ConsoleReporter(console, show_thinking=not args.no_thinking, verbose=args.verbose)
    orch = Orchestrator(
        cfg,
        llm=ClaudeClient(cfg.model),
        sandbox_factory=lambda limits: DockerSandbox(limits, image=image),
        reporter=reporter,
        on_stream=None if args.quiet else reporter.on_stream,
    )
    try:
        result = orch.run(task)
    except KeyboardInterrupt:
        console.print("\ninterrupted: removing sandboxes", style="yellow")
        cleanup_containers()
        return 130
    if getattr(args, "open", False) and result.passed:
        _open_images(result)
    return 0 if result.passed else 1


def _open_images(result) -> None:
    run = result.to_dict().get("how_to_run") or {}
    for out in run.get("outputs", []):
        path = Path(result.solution_dir) / out
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"} and path.is_file():
            if shutil.which("open"):
                subprocess.run(["open", str(path)])
            else:
                console.print(f"output: {path}")


def cmd_demo(args) -> int:
    from .demo import DEMOS
    from .orchestrator import Orchestrator

    if not _docker_ok():
        console.print("Docker is not running. Start Docker Desktop, then retry.", style="red")
        return 2
    console.print("Demo: a scripted model replays a run (no API calls). Everything else is real: "
                  "Docker sandboxes, limits, tools, re-runs, grading and the recovery path.", style="bold yellow")
    with console.status("Preparing the sandbox image (the first run builds it, a few minutes)..."):
        image = ensure_image()
    task, llm = DEMOS[args.which]()
    reporter = ConsoleReporter(console)
    # The fix demo allows one verification round, so a failed attempt goes straight to the post-mortem.
    agent = AgentLimits(max_verify_rounds_per_attempt=1) if args.which == "fix" else AgentLimits()
    orch = Orchestrator(RunConfig(agent=agent, runs_dir="runs"), llm=llm,
                        sandbox_factory=lambda limits: DockerSandbox(limits, image=image),
                        reporter=reporter, on_stream=reporter.on_stream)
    result = orch.run(task)
    return 0 if result.passed else 1


def cmd_doctor(_args) -> int:
    checks = [
        ("docker CLI installed", bool(shutil.which("docker"))),
        ("docker daemon running", _docker_ok()),
        (f"sandbox image built ({image_tag()})",
         _docker_ok() and subprocess.run(["docker", "image", "inspect", image_tag()], capture_output=True).returncode == 0),
        ("Claude API credentials found", _have_credentials()),
    ]
    for name, ok in checks:
        console.print(("✔ " if ok else "✘ ") + name, style="green" if ok else "red")
    if not checks[2][1] and checks[1][1]:
        console.print("  (the image is built automatically on the first run, or with `codeagent build-image`)", style="dim")
    if not checks[3][1]:
        console.print("  run `ant auth login`, or set ANTHROPIC_API_KEY", style="dim")
    return 0 if all(ok for _, ok in checks) else 1


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.cmd in ("run", "build"):
        return cmd_run(args)
    if args.cmd == "build-image":
        with console.status("Building the sandbox image (a few minutes the first time)..."):
            console.print(f"built {ensure_image(force=args.force)}")
        return 0
    if args.cmd == "demo":
        return cmd_demo(args)
    if args.cmd == "cleanup":
        console.print(f"removed {cleanup_containers()} container(s)")
        return 0
    if args.cmd == "doctor":
        return cmd_doctor(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
