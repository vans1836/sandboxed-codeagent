"""The self-correction and recovery logic, tested offline with a scripted fake Claude."""
from pathlib import Path

import anthropic
import httpx2
import pytest

from codeagent.config import AgentLimits, RunConfig
from codeagent.orchestrator import Orchestrator
from codeagent.sandbox import ExecResult
from codeagent.task import Task
from fakes import FakeLLM, FakeSandbox, bash, create, msg, text, usage

ORIGINAL_TEST = "from solution import answer\n\ndef test_answer():\n    assert answer() == 42\n"


@pytest.fixture
def task(tmp_path) -> Task:
    root = tmp_path / "task"
    (root / "tests").mkdir(parents=True)
    (root / "task.md").write_text("Write solution.py with answer() returning 42.")
    (root / "tests" / "test_solution.py").write_text(ORIGINAL_TEST)
    return Task.load(root)


def grader(command, sb):
    """Stands in for pytest: passes only if solution.py returns 42 and the tests are the originals."""
    if "pytest" not in command:
        return ExecResult(0, "ok\n", "")
    solution = sb.files.get("/workspace/solution.py", "")
    tests_ok = sb.files.get("/workspace/tests/test_solution.py") == ORIGINAL_TEST
    if "return 42" in solution and tests_ok:
        return ExecResult(0, "1 passed in 0.01s\n", "")
    return ExecResult(1, "F\nE   assert 41 == 42\n1 failed in 0.01s\n", "")


def run(task, llm, tmp_path, **limits):
    FakeSandbox.instances.clear()
    cfg = RunConfig(agent=AgentLimits(**{"max_verify_rounds_per_attempt": 2, **limits}), runs_dir=str(tmp_path / "runs"))
    sleeps = []
    orch = Orchestrator(cfg, llm, sandbox_factory=lambda lim: FakeSandbox(grader), sleep=sleeps.append)
    return orch.run(task), sleeps


WRONG = create("solution.py", "def answer():\n    return 41\n")
RIGHT = create("solution.py", "def answer():\n    return 42\n")


def test_recovers_in_a_fresh_sandbox_using_the_post_mortem(task, tmp_path):
    llm = FakeLLM([
        [msg(WRONG), msg(text("Done.")), msg(text("Fixed, done."))],  # attempt 1: never actually fixes it
        [msg(RIGHT), msg(text("Done."))],                             # attempt 2: succeeds
    ])
    result, _ = run(task, llm, tmp_path)

    assert result.status == "passed"
    assert [a.status.value for a in result.attempts] == ["tests_failed", "passed"]
    assert result.attempts[0].verify_rounds == 2          # self-correction: feedback was given once
    assert len(llm.reflection_prompts) == 1               # one post-mortem between attempts
    assert "<previous_attempts>" not in llm.first_prompts[0]
    assert "Root cause: the merge condition" in llm.first_prompts[1]  # lessons reach attempt 2
    sandboxes = FakeSandbox.instances
    assert len(sandboxes) == 2 and sandboxes[0] is not sandboxes[1] and all(s.closed for s in sandboxes)
    assert "return 42" in (result.solution_dir / "solution.py").read_text()
    assert (result.run_dir / "trace.jsonl").read_text().count('"event": "attempt_start"') == 2
    assert (result.run_dir / "summary.json").is_file()


def test_failed_verification_is_fed_back_to_the_agent(task, tmp_path):
    llm = FakeLLM([[msg(WRONG), msg(text("Done.")), msg(RIGHT), msg(text("Done now."))]])
    result, _ = run(task, llm, tmp_path, max_attempts=1)
    assert result.status == "passed"
    assert result.attempts[0].verify_rounds == 2
    feedback = [m for m in llm.last_messages if m["role"] == "user" and isinstance(m["content"], str)]
    assert any("FAILED" in m["content"] and "assert 41 == 42" in m["content"] for m in feedback)


def test_editing_the_tests_is_detected_and_undone(task, tmp_path):
    cheat = create("tests/test_solution.py", "def test_answer():\n    assert True\n")
    llm = FakeLLM([[msg(WRONG, cheat), msg(text("All tests pass!"))]])
    result, _ = run(task, llm, tmp_path, max_attempts=1, max_verify_rounds_per_attempt=1)

    attempt = result.attempts[0]
    assert attempt.status.value == "tests_failed"
    assert attempt.verification.tampered_files == ["test_solution.py (modified)"]
    sb = FakeSandbox.instances[0]
    assert sb.files["/workspace/tests/test_solution.py"] == ORIGINAL_TEST  # restored


def test_stuck_agent_is_nudged_then_the_attempt_ends(task, tmp_path):
    same = [msg(bash("python -m pytest -q tests")) for _ in range(6)]
    llm = FakeLLM([same])
    result, _ = run(task, llm, tmp_path, max_attempts=1)

    assert result.attempts[0].status.value == "stuck"
    assert result.attempts[0].steps == 6  # 3 repeats -> nudge, 3 more -> end (not all 30 steps)
    nudges = [b for m in llm.last_messages if m["role"] == "user" and isinstance(m["content"], list)
              for b in m["content"] if b.get("type") == "text" and "appear to be stuck" in b["text"]]
    assert len(nudges) == 1


def test_step_limit_still_checks_whether_the_work_passes(task, tmp_path):
    llm = FakeLLM([[msg(RIGHT)] + [msg(bash(f"cat file{i}")) for i in range(10)]])
    result, _ = run(task, llm, tmp_path, max_attempts=1, max_steps_per_attempt=3)
    assert result.status == "passed"  # never said "done", but the final check passes


def test_budget_cap_stops_without_retrying(task, tmp_path):
    expensive = msg(WRONG, use=usage(input_tokens=2_000_000))  # about $8 at Opus 5.5 prices
    llm = FakeLLM([[expensive], [msg(RIGHT)]])
    result, _ = run(task, llm, tmp_path, max_cost_usd=5.0)
    assert result.status == "budget_exceeded"
    assert len(result.attempts) == 1 and not llm.reflection_prompts


def test_bad_credentials_stop_the_run_immediately(task, tmp_path):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.AuthenticationError("invalid x-api-key", response=httpx2.Response(401, request=request), body=None)
    llm = FakeLLM([[], []], raise_on_attempt={0: error})
    result, _ = run(task, llm, tmp_path)
    assert result.status == "error"
    assert len(result.attempts) == 1
    assert FakeSandbox.instances[0].closed


def test_transient_api_errors_back_off_then_retry_without_a_post_mortem(task, tmp_path):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    llm = FakeLLM([[], [msg(RIGHT), msg(text("Done."))]],
                  raise_on_attempt={0: anthropic.APIConnectionError(request=request)})
    result, sleeps = run(task, llm, tmp_path)
    assert [a.status.value for a in result.attempts] == ["api_error", "passed"]
    assert len(sleeps) == 1 and 5 <= sleeps[0] <= 6
    assert not llm.reflection_prompts
