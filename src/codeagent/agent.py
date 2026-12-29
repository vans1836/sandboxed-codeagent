"""One attempt: the self-correcting agent loop.

    model turn -> tool calls run in the sandbox -> results go back -> model turn -> ...
    task mode:  model says "done"          -> harness runs the official tests
    build mode: model calls submit_result  -> harness re-runs everything, reviewer grades it
    fail: the reasons go back to the model, which keeps fixing. pass: attempt succeeded.

The loop ends when the work passes, or a limit is hit (steps, time, budget, verify rounds),
or the agent is stuck. The orchestrator decides what happens next.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import anthropic
from pydantic import ValidationError

from .build_mode import SUBMIT_NAME, SUBMIT_TOOL, CheckResult, Submission, check_submission
from .config import RunConfig
from .llm import MalformedResponseError, Usage
from .prompts import (NO_SUBMIT_REMINDER, SYSTEM_BUILD, SYSTEM_PROMPT, build_initial_prompt,
                      environment_facts, initial_prompt, verification_feedback)
from .sandbox import Sandbox, SandboxError
from .stuck import StuckDetector
from .task import Task
from .tools import TOOLS, ToolExecutor, action_key
from .trace import EventSink, preview
from .verifier import VerificationResult, verify


class AttemptStatus(str, Enum):
    PASSED = "passed"
    TESTS_FAILED = "tests_failed"        # task mode: said "done", the tests kept failing
    CHECKS_FAILED = "checks_failed"      # build mode: submissions kept being rejected
    STEP_LIMIT = "step_limit"
    TIMEOUT = "timeout"
    STUCK = "stuck"
    BUDGET_EXCEEDED = "budget_exceeded"
    REFUSED = "refused"
    SANDBOX_ERROR = "sandbox_error"
    API_ERROR = "api_error"


@dataclass
class AttemptResult:
    number: int
    status: AttemptStatus
    steps: int = 0
    verify_rounds: int = 0
    verification: VerificationResult | CheckResult | None = None
    submission: Submission | None = None  # build mode: the last valid submit_result call
    final_message: str = ""
    error: str | None = None
    action_log: list[str] = field(default_factory=list)
    duration_s: float = 0.0

    @property
    def succeeded(self) -> bool:
        return self.status == AttemptStatus.PASSED


class FatalRunError(Exception):
    """A problem no retry can fix (bad API key, invalid request). Stops the whole run."""


class Budget:
    """Spend across the whole run, shared by every attempt and every post-mortem."""

    def __init__(self, max_cost_usd: float, model: str):
        self.max_cost_usd = max_cost_usd
        self.model = model
        self.usage = Usage()

    def add(self, usage: Usage) -> None:
        self.usage.add(usage)

    @property
    def cost_usd(self) -> float:
        return self.usage.cost_usd(self.model)

    @property
    def exhausted(self) -> bool:
        return self.cost_usd >= self.max_cost_usd


STUCK_NUDGE = (
    "[harness] You appear to be stuck: you {reason}. Stop and rethink. Re-read the last error "
    "output, question your assumptions, and try a different approach."
)


def run_attempt(
    *,
    number: int,
    max_attempts: int,
    llm: Any,
    sandbox: Sandbox,
    task: Task,
    cfg: RunConfig,
    network: str,
    budget: Budget,
    sink: EventSink,
    lessons: list[str],
    run_deadline: float,
    on_stream: Callable[[Any], None] | None = None,
) -> AttemptResult:
    ag = cfg.agent
    start = time.monotonic()
    deadline = min(start + ag.attempt_timeout_s, run_deadline)
    result = AttemptResult(number=number, status=AttemptStatus.STEP_LIMIT)
    executor = ToolExecutor(sandbox, cfg.sandbox.command_timeout_s)
    stuck = StuckDetector()
    nudged = False
    build = task.is_build
    if build and task.spec is None:
        raise ValueError("build mode needs the planner's spec on the task")
    system = SYSTEM_BUILD if build else SYSTEM_PROMPT
    tools = TOOLS + [SUBMIT_TOOL] if build else TOOLS
    reminders = 0

    def check(submission: Submission) -> CheckResult:
        """Build mode: re-run the submission from scratch and have it reviewed."""
        result.verify_rounds += 1
        result.submission = submission
        c = check_submission(sandbox=sandbox, submission=submission, spec=task.spec, request=task.prompt,
                             reviewer=llm, budget=budget, timeout_s=ag.verify_timeout_s)
        result.verification = c
        _emit_check(sink, number, result.verify_rounds, c)
        return c

    try:
        facts = environment_facts(task, cfg, network)
        make_prompt = build_initial_prompt if build else initial_prompt
        first = make_prompt(task, facts, sandbox.list_dir(), lessons, number, max_attempts)
        messages: list[dict] = [{"role": "user", "content": first}]

        while True:
            # ---- guardrails, checked before every model call ----------------------------
            if result.steps >= ag.max_steps_per_attempt:
                result.status = AttemptStatus.STEP_LIMIT
                break
            if time.monotonic() > deadline:
                result.status = AttemptStatus.TIMEOUT
                break
            if budget.exhausted:
                result.status = AttemptStatus.BUDGET_EXCEEDED
                break

            # ---- one model turn ------------------------------------------------------
            result.steps += 1
            t0 = time.monotonic()
            msg = llm.agent_turn(system=system, messages=messages, tools=tools, on_event=on_stream)
            usage = Usage.from_api(msg.usage)
            budget.add(usage)
            sink.emit(
                "llm_call", attempt=number, step=result.steps, stop_reason=msg.stop_reason,
                latency_s=round(time.monotonic() - t0, 2), run_cost_usd=round(budget.cost_usd, 4),
                **usage.to_dict(),
            )
            # Append the full content (thinking blocks included) unchanged: the history is append-only.
            messages.append({"role": "assistant", "content": msg.content})
            text = "".join(getattr(b, "text", "") for b in msg.content if b.type == "text").strip()
            if text:
                result.final_message = text
            tool_uses = [b for b in msg.content if b.type == "tool_use"]

            if msg.stop_reason == "refusal":
                details = getattr(msg, "stop_details", None)
                result.status = AttemptStatus.REFUSED
                result.error = getattr(details, "explanation", None) or "the model declined this request"
                break

            if msg.stop_reason == "max_tokens":
                # A cut-off tool call may be incomplete: never run it.
                content: list[dict] = [
                    {"type": "tool_result", "tool_use_id": tu.id, "is_error": True,
                     "content": "Not executed: your response hit the output limit before this call was complete."}
                    for tu in tool_uses
                ]
                content.append({"type": "text", "text": "Your last response was cut off at the output limit. "
                                "Continue in smaller steps (smaller files, smaller edits)."})
                messages.append({"role": "user", "content": content})
                continue

            if tool_uses:
                # ---- run every tool call; all results go back in ONE user message ----
                content = []
                submits = [tu for tu in tool_uses if build and tu.name == SUBMIT_NAME]
                submit_slot = None
                for tu in tool_uses:
                    if tu in submits:
                        if tu is submits[-1]:  # checked after the other calls in this response have run
                            submit_slot = len(content)
                            content.append({})
                        else:
                            content.append(_tool_result(tu.id, "Ignored: only the last submit_result call "
                                                        "in a response is checked.", is_error=True))
                        continue
                    outcome = executor.run(tu.name, tu.input)
                    content.append({"type": "tool_result", "tool_use_id": tu.id,
                                    "content": outcome.content, "is_error": outcome.is_error})
                    result.action_log.append(f"[step {result.steps}] {outcome.summary}")
                    stuck.record(action_key(tu.name, tu.input), outcome.content, outcome.failed)
                    sink.emit("tool_call", attempt=number, step=result.steps, tool=tu.name,
                              input=preview(tu.input), summary=outcome.summary,
                              is_error=outcome.is_error, **outcome.meta)

                if submit_slot is not None:
                    tu = submits[-1]
                    try:
                        submission = Submission.model_validate(tu.input)
                    except ValidationError as e:
                        content[submit_slot] = _tool_result(
                            tu.id, f"Invalid submit_result input, nothing was checked: {e}", is_error=True)
                    else:
                        c = check(submission)
                        result.action_log.append(f"[step {result.steps}] submit_result -> {c.summary}")
                        if c.passed:
                            result.status = AttemptStatus.PASSED
                            break
                        rounds_left = ag.max_verify_rounds_per_attempt - result.verify_rounds
                        if rounds_left <= 0:
                            result.status = AttemptStatus.CHECKS_FAILED
                            break
                        content[submit_slot] = _tool_result(tu.id, c.feedback(rounds_left), is_error=True)

                reason = stuck.check()
                if reason:
                    sink.emit("stuck", attempt=number, step=result.steps, reason=reason, ended=nudged)
                    if nudged:
                        result.status = AttemptStatus.STUCK
                        result.error = f"stuck again after a nudge: {reason}"
                        break
                    nudged = True
                    stuck.reset()
                    content.append({"type": "text", "text": STUCK_NUDGE.format(reason=reason)})

                left = ag.max_steps_per_attempt - result.steps
                if left <= 3:
                    goal = "Call submit_result soon." if build else "Prioritise getting the tests to pass."
                    content.append({"type": "text", "text": f"[harness] {left} model turns left in this "
                                    f"attempt. {goal}"})
                messages.append({"role": "user", "content": content})
                continue

            if msg.stop_reason == "pause_turn":
                continue

            if build:
                # Build mode is finished only through submit_result, which is what gets checked.
                reminders += 1
                if reminders > 2:
                    result.status = AttemptStatus.CHECKS_FAILED
                    result.error = "the agent kept ending its turn without calling submit_result"
                    break
                messages.append({"role": "user", "content": NO_SUBMIT_REMINDER})
                continue

            # ---- end_turn: the agent says it is done. Check, don't trust. ----------
            verification = verify(sandbox, task, ag.verify_timeout_s)
            result.verify_rounds += 1
            result.verification = verification
            _emit_verify(sink, number, result.verify_rounds, verification)
            if verification is not None and verification.passed:
                result.status = AttemptStatus.PASSED
                break
            rounds_left = ag.max_verify_rounds_per_attempt - result.verify_rounds
            if rounds_left <= 0:
                result.status = AttemptStatus.TESTS_FAILED
                break
            messages.append({"role": "user", "content": verification_feedback(verification, rounds_left)})

        # The agent may have finished the work without saying so before a limit hit: check once.
        cut_short = result.status in (AttemptStatus.STEP_LIMIT, AttemptStatus.TIMEOUT,
                                      AttemptStatus.STUCK, AttemptStatus.BUDGET_EXCEEDED)
        if cut_short and build and result.submission is not None and not budget.exhausted:
            # It may have fixed a rejected submission but run out of turns before resubmitting.
            if check(result.submission).passed:
                result.status = AttemptStatus.PASSED
        elif cut_short and not build:
            verification = verify(sandbox, task, ag.verify_timeout_s)
            result.verification = verification
            _emit_verify(sink, number, result.verify_rounds + 1, verification, final_check=True)
            if verification and verification.passed:
                result.status = AttemptStatus.PASSED

    except SandboxError as e:
        result.status = AttemptStatus.SANDBOX_ERROR
        result.error = str(e)
    except MalformedResponseError as e:
        result.status = AttemptStatus.API_ERROR
        result.error = str(e)
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError) as e:
        raise FatalRunError(f"{type(e).__name__}: {e.message}") from e
    except anthropic.BadRequestError as e:
        if "too long" in str(e).lower():  # context window exceeded: a fresh attempt can recover
            result.status = AttemptStatus.API_ERROR
            result.error = f"context window exceeded: {e.message}"
        else:
            raise FatalRunError(f"BadRequestError: {e.message}") from e
    except anthropic.RateLimitError as e:
        result.status = AttemptStatus.API_ERROR
        result.error = f"rate limited after SDK retries: {e.message}"
    except anthropic.APIStatusError as e:
        result.status = AttemptStatus.API_ERROR
        result.error = f"API error {e.status_code} after SDK retries: {e.message}"
    except anthropic.APIConnectionError as e:
        result.status = AttemptStatus.API_ERROR
        result.error = f"connection error after SDK retries: {e}"

    result.duration_s = round(time.monotonic() - start, 2)
    return result


def _tool_result(tool_use_id: str, text: str, is_error: bool = False) -> dict:
    return {"type": "tool_result", "tool_use_id": tool_use_id, "content": text, "is_error": is_error}


def _emit_check(sink: EventSink, attempt: int, rnd: int, c: CheckResult) -> None:
    sink.emit(
        "check", attempt=attempt, round=rnd, passed=c.passed, summary=c.summary,
        steps=[{"name": s.name, "ok": s.ok, "detail": s.detail} for s in c.steps],
        verdicts=[v.model_dump() for v in c.review.requirements] if c.review else None,
        problems=c.review.problems if c.review else None,
    )


def _emit_verify(sink: EventSink, attempt: int, rnd: int, v: VerificationResult | None, final_check: bool = False):
    if v is None:
        sink.emit("verify", attempt=attempt, round=rnd, skipped=True)
        return
    sink.emit(
        "verify", attempt=attempt, round=rnd, passed=v.passed, summary=v.summary,
        tampered_files=v.tampered_files, hidden_passed=v.hidden_passed,
        hidden_summary=v.hidden_summary, output_tail=v.output[-1500:], final_check=final_check,
    )
