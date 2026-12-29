"""The recovery loop: up to N attempts, each in a brand-new sandbox.

    build mode only: planner writes the acceptance checklist once, before attempt 1
    attempt fails -> classify the failure -> retry? -> post-mortem -> fresh sandbox + lessons

Why a fresh start instead of letting the agent keep going? After many failed edits the
conversation is long and the model tends to stick with its broken approach. A clean
sandbox plus a short list of lessons gets it out of that rut (the "Reflexion" pattern).
"""
from __future__ import annotations

import json
import random
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import anthropic

from .agent import AttemptResult, AttemptStatus, Budget, FatalRunError, run_attempt
from .config import RunConfig, SandboxLimits
from .llm import Usage
from .prompts import format_lesson, planner_prompt, reflection_prompt
from .sandbox import Sandbox, SandboxError
from .task import Task
from .trace import EventSink, JsonlTracer, MultiSink

# Which failures are worth another attempt, and which deserve a post-mortem first.
RETRYABLE = {
    AttemptStatus.TESTS_FAILED, AttemptStatus.CHECKS_FAILED, AttemptStatus.STEP_LIMIT, AttemptStatus.TIMEOUT, AttemptStatus.STUCK,
    AttemptStatus.REFUSED, AttemptStatus.SANDBOX_ERROR, AttemptStatus.API_ERROR,
}
REFLECT_ON = {AttemptStatus.TESTS_FAILED, AttemptStatus.CHECKS_FAILED, AttemptStatus.STEP_LIMIT,
              AttemptStatus.TIMEOUT, AttemptStatus.STUCK}
# Not retried: PASSED (done), BUDGET_EXCEEDED (more attempts cost more), fatal errors.


@dataclass
class RunResult:
    run_id: str
    task: str
    status: str
    attempts: list[AttemptResult]
    usage: Usage
    cost_usd: float
    duration_s: float
    run_dir: Path
    solution_dir: Path | None = None
    lessons: list[str] = field(default_factory=list)
    spec: Any = None  # build mode: the planner's checklist

    @property
    def passed(self) -> bool:
        return self.status == AttemptStatus.PASSED.value

    def to_dict(self) -> dict:
        final = self.attempts[-1] if self.attempts and self.passed else None
        sub = final.submission if final else None
        return {
            "run_id": self.run_id,
            "task": self.task,
            "status": self.status,
            "cost_usd": round(self.cost_usd, 4),
            "duration_s": round(self.duration_s, 1),
            "usage": self.usage.to_dict(),
            "solution_dir": str(self.solution_dir) if self.solution_dir else None,
            "attempts": [
                {"number": a.number, "status": a.status.value, "steps": a.steps,
                 "verify_rounds": a.verify_rounds, "duration_s": a.duration_s, "error": a.error,
                 "tests": a.verification.summary if a.verification else None}
                for a in self.attempts
            ],
            "lessons": self.lessons,
            "spec": self.spec.model_dump() if self.spec is not None else None,
            "how_to_run": {"run_command": sub.run_command, "test_command": sub.test_command,
                           "outputs": sub.outputs, "summary": sub.summary} if sub else None,
        }


class Orchestrator:
    def __init__(
        self,
        cfg: RunConfig,
        llm: Any,
        sandbox_factory: Callable[[SandboxLimits], Sandbox],
        reporter: EventSink | None = None,
        on_stream: Callable[[Any], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.cfg = cfg
        self.llm = llm
        self.sandbox_factory = sandbox_factory
        self.reporter = reporter
        self.on_stream = on_stream
        self.sleep = sleep

    def run(self, task: Task) -> RunResult:
        cfg, ag = self.cfg, self.cfg.agent
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        run_dir = Path(cfg.runs_dir) / f"{run_id}-{_slug(task.name)}"
        tracer = JsonlTracer(run_dir / "trace.jsonl")
        sink = MultiSink([tracer] + ([self.reporter] if self.reporter else []))
        budget = Budget(ag.max_cost_usd, cfg.model.model)
        limits = cfg.sandbox if task.network is None else replace(cfg.sandbox, network=task.network)

        start = time.monotonic()
        run_deadline = start + ag.run_timeout_s
        attempts: list[AttemptResult] = []
        lessons: list[str] = []
        status = "failed"
        solution_dir: Path | None = None
        sink.emit("run_start", run_id=run_id, task=task.name, run_dir=str(run_dir), config=asdict(cfg))

        try:
            planned = True
            if task.is_build and task.spec is None:
                spec, failure = self._plan(task, limits.network, budget, sink)
                if spec is None:
                    status, planned = failure, False
                else:
                    task = replace(task, spec=spec)
                    (run_dir / "spec.json").write_text(spec.model_dump_json(indent=2))

            for n in range(1, ag.max_attempts + 1) if planned else ():
                if time.monotonic() > run_deadline:
                    status = AttemptStatus.TIMEOUT.value
                    break
                if budget.exhausted:
                    status = AttemptStatus.BUDGET_EXCEEDED.value
                    break

                sink.emit("attempt_start", attempt=n, max_attempts=ag.max_attempts, lessons=len(lessons))
                attempt_dir = run_dir / f"attempt-{n}"
                try:
                    with self.sandbox_factory(limits) as sb:  # a brand-new sandbox every attempt
                        _prepare_workspace(sb, task)
                        result = run_attempt(
                            number=n, max_attempts=ag.max_attempts, llm=self.llm, sandbox=sb, task=task,
                            cfg=cfg, network=limits.network, budget=budget, sink=sink, lessons=lessons,
                            run_deadline=run_deadline, on_stream=self.on_stream,
                        )
                        try:
                            sb.copy_out(attempt_dir / "workspace")
                        except SandboxError as e:
                            sink.emit("export_failed", attempt=n, error=str(e))
                except SandboxError as e:  # the sandbox could not even start
                    result = AttemptResult(number=n, status=AttemptStatus.SANDBOX_ERROR, error=str(e))
                except FatalRunError as e:
                    attempts.append(AttemptResult(number=n, status=AttemptStatus.API_ERROR, error=str(e)))
                    sink.emit("fatal", attempt=n, error=str(e))
                    status = "error"
                    break

                attempts.append(result)
                sink.emit(
                    "attempt_end", attempt=n, status=result.status.value, steps=result.steps,
                    verify_rounds=result.verify_rounds, duration_s=result.duration_s, error=result.error,
                    run_cost_usd=round(budget.cost_usd, 4),
                )

                if result.succeeded:
                    status = result.status.value
                    solution_dir = run_dir / "solution"
                    if (attempt_dir / "workspace").is_dir():
                        shutil.copytree(attempt_dir / "workspace", solution_dir, dirs_exist_ok=True)
                    break
                if result.status not in RETRYABLE:
                    status = result.status.value
                    break
                if n == ag.max_attempts:
                    status = "failed"
                    break

                # ---- recovery path -------------------------------------------------------
                if result.status in REFLECT_ON and not budget.exhausted:
                    lessons.append(self._post_mortem(task, result, budget, sink))
                elif result.status == AttemptStatus.API_ERROR:
                    delay = min(60.0, 5.0 * 2 ** (n - 1)) + random.uniform(0, 1)  # backoff with jitter
                    sink.emit("backoff", attempt=n, seconds=round(delay, 1), reason=result.error)
                    self.sleep(delay)
        finally:
            run = RunResult(
                run_id=run_id, task=task.name, status=status, attempts=attempts, usage=budget.usage,
                cost_usd=budget.cost_usd, duration_s=time.monotonic() - start, run_dir=run_dir,
                solution_dir=solution_dir, lessons=lessons, spec=task.spec,
            )
            (run_dir / "summary.json").write_text(json.dumps(run.to_dict(), indent=2))
            sink.emit("run_end", **run.to_dict())
            tracer.close()
        return run

    def _plan(self, task: Task, network: str, budget: Budget, sink: EventSink):
        """Build mode: one planner call turns the request into a fixed acceptance checklist."""
        sink.emit("plan_start", request=task.prompt)
        try:
            spec, usage = self.llm.plan(planner_prompt(task.prompt, network))
        except (anthropic.APIError, ValueError) as e:
            sink.emit("fatal", attempt=0, error=f"planning failed: {e}")
            return None, "error"
        budget.add(Usage.from_api(usage))
        if spec is None:
            sink.emit("fatal", attempt=0, error="the model declined to plan this request")
            return None, "refused"
        if not spec.requirements:
            sink.emit("fatal", attempt=0, error="the plan has no acceptance requirements")
            return None, "error"
        sink.emit("plan", title=spec.title, summary=spec.summary, assumptions=spec.assumptions,
                  requirements=[r.model_dump() for r in spec.requirements],
                  run_cost_usd=round(budget.cost_usd, 4))
        return spec, None

    def _post_mortem(self, task: Task, result: AttemptResult, budget: Budget, sink: EventSink) -> str:
        reflection = None
        try:
            reflection, usage = self.llm.reflect(reflection_prompt(task, result))
            budget.add(Usage.from_api(usage))
        except anthropic.APIError as e:  # a missing post-mortem must not end the run
            sink.emit("reflection_error", attempt=result.number, error=str(e))
        lesson = format_lesson(result, reflection)
        sink.emit(
            "reflection", attempt=result.number, lesson=lesson,
            root_cause=getattr(reflection, "root_cause", None),
            strategy=getattr(reflection, "strategy", None),
            avoid=getattr(reflection, "avoid", None),
        )
        return lesson


def _prepare_workspace(sb: Sandbox, task: Task) -> None:
    if task.starter_dir:
        sb.copy_in(task.starter_dir, "/workspace")
    if task.tests_dir:
        sb.copy_in(task.tests_dir, "/workspace/tests")


def _slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()[:40] or "task"
