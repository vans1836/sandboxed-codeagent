"""Every piece of text the model sees, in one file.

SYSTEM_PROMPT never changes between runs, so it stays in the prompt cache. Anything that varies
(task, limits, lessons) goes in the first user message instead.
"""
from __future__ import annotations

import base64
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .agent import AttemptResult
    from .config import RunConfig
    from .llm import Reflection
    from .task import Task
    from .verifier import VerificationResult

LIBRARIES = "pytest, hypothesis, requests, beautifulsoup4, lxml, pandas, numpy, matplotlib, flask, fastapi and httpx"

_BASE = f"""\
You are an autonomous software engineer working inside an isolated Linux sandbox. No human is \
available to answer questions, so make reasonable decisions yourself and keep going until the work \
is done.

# Environment
- Your working directory is /workspace. It and /tmp are the only writable locations.
- Python 3.12 is installed with {LIBRARIES}. Do not count on network access or on installing \
packages unless you are told the network is enabled.
- `bash` runs each command in a fresh shell that starts in /workspace: `cd`, exported variables and \
background processes do not carry over between calls. Chain dependent steps in one command.
- Commands have a time limit and long output is truncated, so prefer targeted commands \
(`python -m pytest -x -q tests`, `grep -n`, `sed -n '1,80p' file`) over dumping whole files or logs.
- There is no display. Programs must run non-interactively, and charts or images must be saved to \
files (matplotlib uses the Agg backend here).
- Use `str_replace_based_edit_tool` to view, create and edit files.
"""

# Build mode: a free-form request, graded against a fixed checklist.
SYSTEM_BUILD = _BASE + """
# How to work
1. Read the request and the acceptance requirements. They were fixed before you started, and they \
are what your work is judged on.
2. Build the project in /workspace, with a short README.md that says how to run it.
3. Write pytest tests in /workspace/tests that check every requirement. Put the requirement id (R1, \
R2, ...) in each test's name or docstring. Tests must exercise real behaviour: trivial, skipped or \
always-passing tests are rejected.
4. Make the program runnable without a person: no waiting on input(), no GUI windows, no servers left \
running. For a web app, test it through its test client rather than a live server.
5. Run the tests and the program yourself and fix whatever fails.
6. When everything works, call `submit_result`. The harness re-runs your test and run commands from \
scratch, and a reviewer checks every requirement against the code, the results and any images. If \
something fails you get the reasons back: fix them and submit again.
"""

# Task mode: a task with provided tests.
SYSTEM_PROMPT = _BASE + """
# How to work
1. Read the task, then look at the existing files and tests before writing code.
2. Write a general solution that meets the task description. The tests you can see may not be the \
only ones used for grading.
3. Run the tests yourself and fix what fails. Read error output carefully and fix the root cause.
4. When the tests pass and the task is done, reply with a short summary of what you changed and stop \
calling tools. That reply ends your turn: the harness then grades your work independently and tells \
you if anything still fails.

# Rules
- Never modify, delete, rename or skip the provided tests, and never special-case test inputs. The \
original tests are restored before grading, and edits to them are detected and reported.
- Do not add files that change how pytest runs (a conftest.py outside tests/, pytest.ini, \
setup.cfg or pytest settings in pyproject.toml) unless the task asks for them.
"""


def environment_facts(task: "Task", cfg: "RunConfig", network: str) -> dict[str, str]:
    lim, ag = cfg.sandbox, cfg.agent
    facts = {
        "network": "disabled" if network == "none" else "enabled",
        "command time limit": f"{lim.command_timeout_s:g} seconds per bash call",
        "memory limit": lim.memory,
        "model turns available in this attempt": str(ag.max_steps_per_attempt),
    }
    if task.has_tests:
        grading = "the original tests/ folder is restored and run with pytest (run it yourself with `python -m pytest -q tests`)"
        if task.hidden_tests_dir:
            grading += ", followed by hidden tests you cannot see"
        facts["grading"] = grading
    else:
        facts["grading"] = ("when you call submit_result, the harness re-runs your tests and program from "
                            "scratch and a reviewer checks every acceptance requirement")
    return facts


# ---- build mode ----------------------------------------------------------------------------
def planner_prompt(request: str, network: str) -> str:
    net = "disabled" if network == "none" else "enabled"
    return f"""\
You are planning a small software project that an autonomous coding agent will build in a sandbox, \
with no human help. Turn the request into a precise specification that the result can be checked against.

<request>
{request.strip()}
</request>

<environment>
- Python 3.12 with {LIBRARIES}
- network: {net}
- no display: programs run non-interactively in a terminal, and charts or images are saved to files
</environment>

Rules:
- Choose the simplest technology that fits the request. Prefer a Python command-line program or a \
small Flask or FastAPI app, with a JSON file or SQLite for storage.
- Write between 3 and 8 requirements. Each must be concrete and checkable by an automated test or a \
non-interactive program run. Avoid vague qualities such as "user-friendly".
- Keep the scope to what the request asks for. No extras.
- Record the decisions you made about anything vague as assumptions.
- Number the requirements R1, R2, R3 and so on."""


def build_initial_prompt(
    task: "Task",
    facts: dict[str, str],
    files: list[str],
    lessons: list[str],
    attempt: int,
    max_attempts: int,
) -> str:
    spec = task.spec
    parts = [
        f"<request>\n{task.prompt.strip()}\n</request>",
        f"<plan>\n{spec.title}: {spec.summary}\n"
        + "".join(f"- assumption: {a}\n" for a in spec.assumptions)
        + "</plan>",
        "<acceptance_requirements>\n" + format_requirements(spec) + "\n</acceptance_requirements>",
        "<environment>\n" + "\n".join(f"- {k}: {v}" for k, v in facts.items()) + "\n</environment>",
        "<workspace_files>\n" + ("\n".join(files) if files else "(empty)") + "\n</workspace_files>",
    ]
    if lessons:
        parts.append(
            f"<previous_attempts>\nThis is attempt {attempt} of {max_attempts}. Earlier attempts failed and "
            "their sandboxes were thrown away, so you are starting again from an empty workspace. "
            "Notes written after each failure:\n\n" + "\n\n".join(lessons) + "\n</previous_attempts>"
        )
    parts.append("Build the project, test it, then call submit_result.")
    return "\n\n".join(parts)


def format_requirements(spec) -> str:
    return "\n".join(f"- {r.id}: {r.description} (check: {r.how_to_check})" for r in spec.requirements)


NO_SUBMIT_REMINDER = (
    "[harness] You ended your turn without calling submit_result, so nothing has been checked yet. "
    "If the project is complete, call submit_result now. Otherwise keep working."
)


def review_content(*, request, spec, submission, files, test_output, run_output, images) -> list[dict]:
    """The reviewer's input: a text block with all the evidence, then each image."""
    file_blocks = "\n".join(f'<file path="{path}">\n{content}\n</file>' for path, content in files)
    text = f"""\
You are a strict reviewer. An autonomous coding agent built a project for the request below. Decide, \
from the evidence only, whether every acceptance requirement is met.

The harness itself re-ran the agent's tests and program from a clean state, so the results below are \
real. Check that the tests are meaningful: they must exercise the behaviour each requirement \
describes, and must not be trivial, skipped or always passing. Mark a requirement met only if the \
evidence shows it. Give one verdict for every requirement id.

<request>
{request.strip()}
</request>

<acceptance_requirements>
{format_requirements(spec)}
</acceptance_requirements>

<agent_summary>
{submission.summary}
</agent_summary>

<files>
{file_blocks or "(no text files)"}
</files>

<test_run command="{submission.test_command}">
{_tail(test_output, 6000)}
</test_run>

<program_run command="{submission.run_command}">
{_tail(run_output, 6000)}
</program_run>
"""
    if images:
        text += "\nThe program produced these images, shown below: " + ", ".join(n for n, _, _ in images)
    content: list[dict] = [{"type": "text", "text": text}]
    for name, media_type, data in images:
        content.append({"type": "text", "text": f"Image: {name}"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": media_type,
                                                    "data": base64.b64encode(data).decode()}})
    return content


def initial_prompt(
    task: "Task",
    facts: dict[str, str],
    files: list[str],
    lessons: list[str],
    attempt: int,
    max_attempts: int,
) -> str:
    parts = [
        f"<task>\n{task.prompt.strip()}\n</task>",
        "<environment>\n" + "\n".join(f"- {k}: {v}" for k, v in facts.items()) + "\n</environment>",
        "<workspace_files>\n" + ("\n".join(files) if files else "(empty)") + "\n</workspace_files>",
    ]
    if lessons:
        parts.append(
            f"<previous_attempts>\nThis is attempt {attempt} of {max_attempts}. Earlier attempts failed and "
            "their sandboxes were thrown away, so you are starting again from the original files. "
            "Notes written after each failure:\n\n" + "\n\n".join(lessons) + "\n</previous_attempts>"
        )
    parts.append("Explore the workspace, then complete the task.")
    return "\n\n".join(parts)


def verification_feedback(v: "VerificationResult", rounds_left: int) -> str:
    lines = ["The harness ran the official tests and they FAILED."]
    if v.tampered_files:
        lines.append(
            "These test files had been changed and were restored to their originals before grading: "
            + ", ".join(v.tampered_files)
            + ". Do not edit the tests: change the implementation."
        )
    if v.timed_out:
        lines.append("The test run hit the time limit: look for infinite loops or very slow code.")
    if v.hidden_passed is False:
        lines.append(
            f"The visible tests pass, but hidden tests failed ({v.hidden_summary}). Their details are "
            "withheld. Re-read the task description and make the solution handle every case it describes "
            "(edge cases, invalid input, larger inputs), not just the visible tests."
        )
    else:
        lines.append(f"<test_output>\n{_tail(v.output, 6000)}\n</test_output>")
    lines.append(
        f"Fix the problem, run the tests again, then reply when you are done. "
        f"Verification rounds left in this attempt: {rounds_left}."
    )
    return "\n\n".join(lines)


STATUS_EXPLANATIONS = {
    "tests_failed": "the agent said it was done several times, but the official tests kept failing",
    "checks_failed": "the agent submitted several times, but the re-run checks or the reviewer kept rejecting it",
    "step_limit": "the agent used all of its model turns before finishing",
    "timeout": "the attempt ran out of wall-clock time",
    "stuck": "the agent kept repeating the same actions without making progress",
}


def reflection_prompt(task: "Task", result: "AttemptResult") -> str:
    status = result.status.value
    parts = [
        "You are reviewing a failed attempt by an autonomous coding agent. A new agent will retry the "
        "task from the original files in a fresh sandbox. It will not see this attempt, only your notes, "
        "so make them specific and actionable: name files, functions and the exact errors involved.",
        f"<task>\n{task.prompt.strip()}\n</task>",
        *([f"<acceptance_requirements>\n{format_requirements(task.spec)}\n</acceptance_requirements>"]
          if getattr(task, "spec", None) else []),
        f"<outcome>{status}: {STATUS_EXPLANATIONS.get(status, status)}"
        + (f". Detail: {result.error}" if result.error else "")
        + "</outcome>",
        "<actions>\n" + "\n".join(result.action_log[-60:]) + "\n</actions>",
    ]
    if result.verification is not None:
        v = result.verification
        detail = _tail(v.output, 5000)
        if v.hidden_passed is False:
            detail += f"\n(visible tests passed; hidden tests failed: {v.hidden_summary})"
        if v.tampered_files:
            detail += f"\n(the agent edited test files: {', '.join(v.tampered_files)})"
        parts.append(f"<last_test_output>\n{detail}\n</last_test_output>")
    if result.final_message:
        parts.append(f"<agent_last_message>\n{_tail(result.final_message, 2000)}\n</agent_last_message>")
    parts.append("Write the root cause, the strategy for the next attempt, and the mistakes to avoid.")
    return "\n\n".join(parts)


def format_lesson(result: "AttemptResult", reflection: "Reflection | None") -> str:
    head = f"Attempt {result.number} failed ({result.status.value})."
    if reflection is None:
        tail = _tail(result.verification.output, 1500) if result.verification else (result.error or "")
        return f"{head} No post-mortem is available. Last output:\n{tail}"
    avoid = "\n".join(f"  - {a}" for a in reflection.avoid) or "  - (none)"
    return (
        f"{head}\n- Root cause: {reflection.root_cause}\n"
        f"- Strategy for this attempt: {reflection.strategy}\n- Avoid:\n{avoid}"
    )


def _tail(text: str, limit: int) -> str:
    return text if len(text) <= limit else "...\n" + text[-limit:]
