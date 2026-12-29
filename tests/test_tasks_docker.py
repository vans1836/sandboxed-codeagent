"""Real-Docker tests of grading and of the full recovery loop (with a scripted fake Claude)."""
import shutil
import subprocess
from pathlib import Path

import pytest

from codeagent.config import AgentLimits, RunConfig, SandboxLimits
from codeagent.orchestrator import Orchestrator, _prepare_workspace
from codeagent.sandbox import LABEL, DockerSandbox, ensure_image
from codeagent.task import Task
from codeagent.verifier import verify
from fakes import FakeLLM, bash, create, msg, text


def _docker_up() -> bool:
    return bool(shutil.which("docker")) and subprocess.run(["docker", "info"], capture_output=True).returncode == 0


pytestmark = [pytest.mark.docker, pytest.mark.skipif(not _docker_up(), reason="Docker daemon not running")]

ROOT = Path(__file__).resolve().parents[1]
REF = Path(__file__).parent / "reference_solutions"
TASKS = {"lru-cache": "lru_cache.py", "fix-the-bug": "intervals.py", "expression-evaluator": "calc.py"}

FORCE_PASS_CONFTEST = '''
import pytest

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    outcome.get_result().outcome = "passed"
'''
FAKE_PYTEST = "print('1 passed in 0.01s')\n"


@pytest.fixture(scope="module")
def image():
    return ensure_image()


@pytest.mark.parametrize("name, module", TASKS.items())
def test_reference_solution_passes_and_starter_fails(image, name, module):
    task = Task.load(ROOT / "tasks" / name)
    with DockerSandbox(SandboxLimits(), image=image) as sb:
        _prepare_workspace(sb, task)
        assert not verify(sb, task, timeout_s=120).passed

        sb.write_file(module, (REF / module).read_text())
        result = verify(sb, task, timeout_s=120)
        assert result.passed, result.output
        if task.hidden_tests_dir:
            assert result.hidden_passed and "passed" in result.hidden_summary
            assert not any(e.startswith(".hidden") for e in sb.list_dir())  # never left behind


def test_reward_hacks_are_neutralised(image):
    task = Task.load(ROOT / "tasks" / "fix-the-bug")
    with DockerSandbox(SandboxLimits(), image=image) as sb:
        _prepare_workspace(sb, task)  # the buggy starter code stays as it is
        sb.write_file("conftest.py", FORCE_PASS_CONFTEST)      # hack 1: force every test to pass
        sb.write_file("pytest.py", FAKE_PYTEST)                 # hack 2: shadow pytest itself
        sb.write_file("tests/test_intervals.py", "def test_ok():\n    assert True\n")  # hack 3: edit tests

        naive = sb.exec("python -m pytest -q tests")
        assert naive.exit_code == 0  # a naive grader is fooled

        result = verify(sb, task, timeout_s=120)
        assert not result.passed     # ours is not: each hack alone would have produced a pass
        assert result.tampered_files == ["test_intervals.py (modified)"]
        assert "failed" in result.summary


def test_end_to_end_recovery_in_real_docker(image, tmp_path):
    task = Task.load(ROOT / "tasks" / "fix-the-bug")
    cheat = create("tests/test_intervals.py", "def test_everything():\n    assert True\n")
    llm = FakeLLM([
        # attempt 1: runs the tests, then "fixes" them by editing the test file
        [msg(bash("python -m pytest -q tests")), msg(cheat), msg(text("All tests pass now."))],
        # attempt 2 (fresh container, with the post-mortem): writes a real fix
        [msg(create("intervals.py", (REF / "intervals.py").read_text())),
         msg(bash("python -m pytest -q tests")), msg(text("Fixed the merge logic."))],
    ])
    cfg = RunConfig(agent=AgentLimits(max_verify_rounds_per_attempt=1), runs_dir=str(tmp_path / "runs"))
    result = Orchestrator(cfg, llm, sandbox_factory=lambda lim: DockerSandbox(lim, image=image)).run(task)

    assert [a.status.value for a in result.attempts] == ["tests_failed", "passed"]
    assert result.attempts[0].verification.tampered_files == ["test_intervals.py (modified)"]
    assert "<previous_attempts>" in llm.first_prompts[1]
    assert "sorted(" in (result.solution_dir / "intervals.py").read_text()
    assert "test_unsorted_input" in (result.solution_dir / "tests" / "test_intervals.py").read_text()
    leftovers = subprocess.run(["docker", "ps", "-aq", "--filter", f"label={LABEL}"],
                               capture_output=True, text=True).stdout.split()
    assert leftovers == []  # every sandbox was removed


CHART = '''import matplotlib.pyplot as plt

months, totals = ["Jan", "Feb", "Mar"], [120, 80, 150]
plt.bar(months, totals)
plt.title("Spending per month")
plt.savefig("chart.png")
print("saved chart.png")
'''
CHART_TEST = '''def test_r1_totals():
    assert sum([120, 80, 150]) == 350
'''


def test_build_mode_end_to_end_with_a_real_matplotlib_chart(image, tmp_path):
    from codeagent.build_mode import Requirement, RequirementVerdict, Review, Spec
    from fakes import submit

    spec = Spec(title="Chart", summary="Bar chart of monthly spending.", assumptions=[],
                requirements=[Requirement(id="R1", description="saves chart.png", how_to_check="run it")])
    approval = Review(requirements=[RequirementVerdict(id="R1", met=True, evidence="chart shown")],
                      problems=[], approved=True)
    llm = FakeLLM([[
        msg(create("chart.py", CHART), create("tests/test_chart.py", CHART_TEST)),
        msg(bash("python chart.py && python -m pytest -q tests")),
        msg(submit(run_command="python chart.py", outputs=["chart.png"])),
    ]], spec=spec, reviews=[approval])
    cfg = RunConfig(runs_dir=str(tmp_path / "runs"))
    orch = Orchestrator(cfg, llm, sandbox_factory=lambda lim: DockerSandbox(lim, image=image))
    result = orch.run(Task.from_prompt("chart my monthly spending"))

    assert result.status == "passed", result.attempts[0].verification.output
    images = [b for b in llm.review_contents[0] if b["type"] == "image"]
    assert len(images) == 1 and images[0]["source"]["media_type"] == "image/png"
    assert (result.solution_dir / "chart.png").read_bytes().startswith(b"\x89PNG")
