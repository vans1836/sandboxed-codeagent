"""Build mode, tested offline: planner -> builder -> re-run checks -> reviewer -> feedback -> retry."""
import json

import pytest

from codeagent.build_mode import Requirement, RequirementVerdict, Review, Spec, image_media_type
from codeagent.config import AgentLimits, RunConfig
from codeagent.orchestrator import Orchestrator
from codeagent.prompts import NO_SUBMIT_REMINDER
from codeagent.sandbox import ExecResult
from codeagent.task import Task
from fakes import PNG, PNG_B64, FakeLLM, FakeSandbox, create, msg, submit, text

SPEC = Spec(
    title="Expense chart",
    summary="Read expenses.csv and save a bar chart of spending per month.",
    assumptions=["The CSV has date and amount columns."],
    requirements=[
        Requirement(id="R1", description="Totals per month are computed correctly.", how_to_check="unit test"),
        Requirement(id="R2", description="chart.png is a bar chart with one bar per month.", how_to_check="run it"),
    ],
)
REQUEST = "Build a tool that charts my monthly spending from a CSV file"


def approve():
    return Review(requirements=[RequirementVerdict(id="R1", met=True, evidence="test_totals passes"),
                                RequirementVerdict(id="R2", met=True, evidence="the chart shows 3 bars")],
                  problems=[], approved=True)


def reject_r2(problem="the chart has no axis labels, so the months cannot be read"):
    return Review(requirements=[RequirementVerdict(id="R1", met=True, evidence="test_totals passes"),
                                RequirementVerdict(id="R2", met=False, evidence="the bars are unlabelled")],
                  problems=[problem], approved=False)


def app(command, sb):
    """Stands in for the real commands: pytest passes, `python chart.py` draws chart.png if the code says so."""
    if "pytest" in command:
        return ExecResult(0, "..\n2 passed in 0.05s\n", "")
    if command == "python chart.py":
        code = sb.files.get("/workspace/chart.py", "")
        if "raise" in code:
            return ExecResult(1, "", "Traceback (most recent call last):\nKeyError: 'amount'\n")
        if "savefig" in code:
            sb.files["/workspace/chart.png"] = PNG
        return ExecResult(0, "saved chart.png\n", "")
    return ExecResult(0, "", "")


def run(llm, tmp_path, handler=app, **limits):
    FakeSandbox.instances.clear()
    cfg = RunConfig(agent=AgentLimits(**{"max_verify_rounds_per_attempt": 2, **limits}), runs_dir=str(tmp_path / "runs"))
    orch = Orchestrator(cfg, llm, sandbox_factory=lambda lim: FakeSandbox(handler), sleep=lambda s: None)
    return orch.run(Task.from_prompt(REQUEST))


GOOD = create("chart.py", "plt.savefig('chart.png')\n")
SUBMIT = submit(run_command="python chart.py", outputs=["chart.png"])


def test_plan_build_check_review_pass_and_the_reviewer_sees_the_chart(tmp_path):
    stale = create("chart.png", "not really a png")  # must be deleted before the re-run
    llm = FakeLLM([[msg(GOOD, stale), msg(SUBMIT)]], spec=SPEC, reviews=[approve()])
    result = run(llm, tmp_path)

    assert result.status == "passed"
    assert REQUEST in llm.plan_prompts[0]
    assert "submit_result" in llm.tool_names and "submit_result" in llm.systems[0]
    assert "R2: chart.png is a bar chart" in llm.first_prompts[0]  # the checklist reaches the builder
    # the reviewer got the code, the re-run output and the real image (not the stale text file)
    review = llm.review_contents[0]
    assert "plt.savefig" in review[0]["text"] and "saved chart.png" in review[0]["text"]
    images = [b for b in review if b["type"] == "image"]
    assert images == [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_B64}}]
    assert "rm -f -- /workspace/chart.png" in FakeSandbox.instances[0].commands
    # the run directory records the plan and how to run the result
    assert json.loads((result.run_dir / "spec.json").read_text())["title"] == "Expense chart"
    summary = json.loads((result.run_dir / "summary.json").read_text())
    assert summary["how_to_run"]["run_command"] == "python chart.py"
    assert (result.solution_dir / "chart.png").read_bytes() == PNG
    assert result.cost_usd > 0  # planner, builder and reviewer all count against the budget


def test_reviewer_rejection_goes_back_to_the_agent_which_fixes_it(tmp_path):
    fixed = create("chart.py", "plt.xlabel('month')\nplt.savefig('chart.png')\n")
    llm = FakeLLM([[msg(GOOD), msg(SUBMIT), msg(fixed), msg(submit(run_command="python chart.py", outputs=["chart.png"]))]],
                  spec=SPEC, reviews=[reject_r2(), approve()])
    result = run(llm, tmp_path)

    assert result.status == "passed"
    assert result.attempts[0].verify_rounds == 2
    feedback = [b for m in llm.last_messages if m["role"] == "user" and isinstance(m["content"], list)
                for b in m["content"] if b.get("type") == "tool_result" and "REJECTED" in str(b.get("content"))]
    assert len(feedback) == 1 and feedback[0]["is_error"]
    assert "R2: the bars are unlabelled" in feedback[0]["content"]
    assert "no axis labels" in feedback[0]["content"]


def test_a_program_that_crashes_is_not_reviewed_and_the_retry_gets_a_post_mortem(tmp_path):
    broken = create("chart.py", "raise KeyError('amount')\n")
    llm = FakeLLM([[msg(broken), msg(SUBMIT)], [msg(GOOD), msg(SUBMIT)]], spec=SPEC, reviews=[approve()])
    result = run(llm, tmp_path, max_verify_rounds_per_attempt=1)

    assert [a.status.value for a in result.attempts] == ["checks_failed", "passed"]
    assert len(llm.review_contents) == 1  # only the working version was reviewed
    first_check = result.attempts[0].verification
    assert [(s.name, s.ok) for s in first_check.steps] == [("tests", True), ("run", False), ("output chart.png", False)]
    assert "KeyError: 'amount'" in llm.reflection_prompts[0]
    assert "<acceptance_requirements>" in llm.reflection_prompts[0]
    assert "Root cause" in llm.first_prompts[1]


def test_ending_the_turn_without_submitting_gets_a_reminder(tmp_path):
    llm = FakeLLM([[msg(GOOD), msg(text("All done!")), msg(SUBMIT)]], spec=SPEC, reviews=[approve()])
    result = run(llm, tmp_path)
    assert result.status == "passed"
    assert any(m["role"] == "user" and m["content"] == NO_SUBMIT_REMINDER for m in llm.last_messages)


def test_never_submitting_fails_the_attempt(tmp_path):
    llm = FakeLLM([[msg(GOOD)] + [msg(text("Done.")) for _ in range(3)]], spec=SPEC)
    result = run(llm, tmp_path, max_attempts=1)
    assert result.attempts[0].status.value == "checks_failed"
    assert "without calling submit_result" in result.attempts[0].error


def test_invalid_submit_input_is_reported_and_does_not_use_a_round(tmp_path):
    bad = msg(submit(outputs=["chart.png"]))
    bad.content[0].input.pop("run_command")
    llm = FakeLLM([[msg(GOOD), bad, msg(SUBMIT)]], spec=SPEC, reviews=[approve()])
    result = run(llm, tmp_path)
    assert result.status == "passed"
    assert result.attempts[0].verify_rounds == 1
    errors = [b for m in llm.last_messages if m["role"] == "user" and isinstance(m["content"], list)
              for b in m["content"] if b.get("type") == "tool_result" and b.get("is_error")]
    assert "Invalid submit_result input" in errors[0]["content"] and "run_command" in errors[0]["content"]


@pytest.mark.parametrize("output", ["1 skipped in 0.01s\n", "no tests ran in 0.01s\n"])
def test_tests_that_check_nothing_are_rejected(tmp_path, output):
    def handler(command, sb):
        return ExecResult(0, output, "") if "pytest" in command else app(command, sb)

    llm = FakeLLM([[msg(GOOD), msg(SUBMIT)]], spec=SPEC)
    result = run(llm, tmp_path, handler=handler, max_attempts=1, max_verify_rounds_per_attempt=1)
    assert result.attempts[0].status.value == "checks_failed"
    assert not llm.review_contents


def test_a_missing_verdict_is_not_an_approval(tmp_path):
    partial = Review(requirements=[RequirementVerdict(id="R1", met=True, evidence="ok")], problems=[], approved=True)
    llm = FakeLLM([[msg(GOOD), msg(SUBMIT)]], spec=SPEC, reviews=[partial])
    result = run(llm, tmp_path, max_attempts=1, max_verify_rounds_per_attempt=1)
    assert result.attempts[0].status.value == "checks_failed"
    assert "no verdict for R2" in result.attempts[0].verification.summary or \
        any("no verdict for R2" in s.detail for s in result.attempts[0].verification.steps)


def test_planner_refusal_ends_the_run_before_any_sandbox_starts(tmp_path):
    llm = FakeLLM([[]], spec=None)
    result = run(llm, tmp_path)
    assert result.status == "refused" and result.attempts == []
    assert FakeSandbox.instances == []


def test_image_types_are_recognised_by_their_bytes():
    assert image_media_type(PNG[:16]) == "image/png"
    assert image_media_type(b"\xff\xd8\xff\xe0" + b"\x00" * 12) == "image/jpeg"
    assert image_media_type(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"
    assert image_media_type(b"<svg xmlns=") is None
