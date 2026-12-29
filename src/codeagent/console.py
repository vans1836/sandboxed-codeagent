"""Live terminal output. Consumes the same events that go to trace.jsonl."""
from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


class ConsoleReporter:
    def __init__(self, console: Console | None = None, show_thinking: bool = True, verbose: bool = False):
        self.console = console or Console(highlight=False)
        self.show_thinking = show_thinking
        self.verbose = verbose
        self._mode: str | None = None  # what is currently being streamed: "thinking" | "text"

    # ---- streaming tokens from the model ---------------------------------------------
    def on_stream(self, event) -> None:
        kind = getattr(event, "type", None)
        if kind == "thinking" and self.show_thinking:
            self._stream(event.thinking, "thinking")
        elif kind == "text":
            self._stream(event.text, "text")
        elif kind == "content_block_start":
            self._end_stream()

    def _stream(self, chunk: str, mode: str) -> None:
        if not chunk:
            return
        if self._mode != mode:
            self._end_stream()
            label = Text("  thinking ", style="dim") if mode == "thinking" else Text("  claude ", style="bold magenta")
            self.console.print(label, end="")
            self._mode = mode
        self.console.print(Text(chunk, style="dim italic" if mode == "thinking" else ""), end="")

    def _end_stream(self) -> None:
        if self._mode:
            self.console.print()
            self._mode = None

    # ---- harness events --------------------------------------------------------------
    def emit(self, event: str, **d) -> None:
        self._end_stream()
        c = self.console
        if event == "run_start":
            c.rule(Text(f"codeagent · {d['task']}", style="bold"))
            c.print(Text(f"run directory: {d['run_dir']}", style="dim"))
        elif event == "plan_start":
            c.print()
            c.print(Text("Planning: turning the request into an acceptance checklist...", style="cyan"))
        elif event == "plan":
            self._plan(d)
        elif event == "check":
            self._check(d)
        elif event == "attempt_start":
            c.print()
            c.rule(Text(f"Attempt {d['attempt']}/{d['max_attempts']}", style="bold cyan"))
            if d["lessons"]:
                c.print(Text(f"fresh sandbox, carrying {d['lessons']} lesson(s) from earlier attempts", style="cyan"))
        elif event == "llm_call" and self.verbose:
            c.print(Text(
                f"  · step {d['step']} · in {d['input_tokens']} / out {d['output_tokens']} / "
                f"cache read {d['cache_read_tokens']} · run cost ${d['run_cost_usd']:.4f}", style="dim"))
        elif event == "tool_call":
            failed = d.get("is_error") or d.get("exit_code", 0) not in (0, None)
            icon = "$" if d["tool"] == "bash" else "✎"
            line = Text(f"  {icon} ", style="bold")
            line.append(d["summary"].removeprefix("$ "), style="red" if failed else "green")
            if d.get("duration_s") is not None:
                line.append(f"  ({d['duration_s']:.1f}s)", style="dim")
            c.print(line)
            if failed and d.get("error_line"):
                c.print(Text(f"      {d['error_line']}", style="red"))
        elif event == "verify":
            self._verify(d)
        elif event == "stuck":
            action = "ending the attempt" if d["ended"] else "nudging the agent to change approach"
            c.print(Text(f"  ⚠ stuck: {d['reason']} -> {action}", style="yellow"))
        elif event == "reflection":
            c.print(Panel(Text(d["lesson"]), title="post-mortem -> carried into the next attempt",
                          border_style="yellow", expand=False))
        elif event == "reflection_error":
            c.print(Text(f"  post-mortem failed ({d['error']}); continuing without it", style="yellow"))
        elif event == "backoff":
            c.print(Text(f"  API problem ({d['reason']}); waiting {d['seconds']}s before retrying", style="yellow"))
        elif event == "attempt_end":
            style = "bold green" if d["status"] == "passed" else "bold red"
            msg = Text(f"attempt {d['attempt']}: {d['status']}", style=style)
            msg.append(f" · {d['steps']} model turns · {d['duration_s']:.0f}s · run cost ${d['run_cost_usd']:.3f}",
                       style="dim")
            if d.get("error"):
                msg.append(f"\n  {d['error']}", style="red")
            c.print(msg)
        elif event == "fatal":
            c.print(Text(f"fatal error, not retrying: {d['error']}", style="bold red"))
        elif event == "run_end":
            self._summary(d)

    def _verify(self, d: dict) -> None:
        c = self.console
        if d.get("skipped"):
            c.print(Text("  no tests for this task: accepting the agent's result", style="yellow"))
            return
        label = "final check" if d.get("final_check") else f"verification round {d['round']}"
        if d.get("tampered_files"):
            c.print(Text(f"  ⚠ test files were edited, restored before grading: {', '.join(d['tampered_files'])}",
                         style="yellow"))
        if d["passed"]:
            extra = f"; hidden tests: {d['hidden_summary']}" if d.get("hidden_summary") else ""
            c.print(Text(f"  ✔ {label}: tests passed ({d['summary']}{extra})", style="bold green"))
            return
        if d.get("hidden_passed") is False:
            c.print(Text(f"  ✘ {label}: visible tests pass, hidden tests fail ({d['hidden_summary']})",
                         style="bold red"))
            return
        c.print(Text(f"  ✘ {label}: tests failed ({d['summary']})", style="bold red"))
        tail = "\n".join(d.get("output_tail", "").splitlines()[-12:])
        if tail:
            c.print(Text("    " + tail.replace("\n", "\n    "), style="dim"))

    def _summary(self, d: dict) -> None:
        c = self.console
        c.print()
        ok = d["status"] == "passed"
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_row("result", Text(d["status"].upper(), style="bold green" if ok else "bold red"))
        table.add_row("attempts", " -> ".join(f"{a['number']}:{a['status']}" for a in d["attempts"]) or "none")
        u = d["usage"]
        table.add_row("tokens", f"in {u['input_tokens']:,} · out {u['output_tokens']:,} · "
                                f"cache write {u['cache_write_tokens']:,} · cache read {u['cache_read_tokens']:,}")
        table.add_row("cost (est.)", f"${d['cost_usd']:.3f}")
        table.add_row("time", f"{d['duration_s']:.0f}s")
        if d.get("solution_dir"):
            table.add_row("solution", d["solution_dir"])
        run = d.get("how_to_run")
        if run:
            table.add_row("what it built", run["summary"])
            table.add_row("try it", f"cd {d['solution_dir']} && {run['run_command']}")
            if run["outputs"]:
                table.add_row("outputs", ", ".join(f"{d['solution_dir']}/{o}" for o in run["outputs"]))
        c.print(Panel(table, title="run summary", border_style="green" if ok else "red", expand=False))

    def _plan(self, d: dict) -> None:
        body = Text(d["summary"] + "\n")
        for a in d["assumptions"]:
            body.append(f"\nassumption: {a}", style="dim")
        body.append("\n\nAcceptance checklist (fixed before any code is written):", style="bold")
        for r in d["requirements"]:
            body.append(f"\n  {r['id']}  ", style="bold cyan")
            body.append(r["description"])
        self.console.print(Panel(body, title=f"plan: {d['title']}", border_style="cyan", expand=False))

    def _check(self, d: dict) -> None:
        c = self.console
        c.print(Text(f"  ▶ submission {d['round']}: the harness re-runs everything from scratch", style="bold"))
        for step in d["steps"]:
            line = Text("    ✔ " if step["ok"] else "    ✘ ", style="green" if step["ok"] else "red")
            line.append(f"{step['name']}: ", style="bold")
            line.append(step["detail"])
            c.print(line)
        for v in d.get("verdicts") or []:
            line = Text("      ✔ " if v["met"] else "      ✘ ", style="green" if v["met"] else "red")
            line.append(f"{v['id']}  ", style="bold")
            line.append(v["evidence"], style="" if not v["met"] else "dim")
            c.print(line)
        for problem in (d.get("problems") or []) if not d["passed"] else []:
            c.print(Text(f"      fix: {problem}", style="yellow"))
        if d["passed"]:
            c.print(Text("  ✔ accepted: every requirement met", style="bold green"))
        else:
            c.print(Text("  ✘ rejected: the reasons go back to the agent", style="bold red"))
