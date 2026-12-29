"""Build mode: turn a free-form prompt ("build a to-do app") into checked, working code.

    planner  -> a fixed acceptance checklist, written before any code exists (structured output)
    builder  -> the normal agent loop, plus a submit_result tool
    checker  -> the harness re-runs the agent's tests and program from scratch and checks the
                output files it promised
    reviewer -> a separate Claude call grades every checklist item against that evidence and
                looks at any images (charts) the program produced

The checklist is fixed up front, so the builder cannot move the goalposts.
"""
from __future__ import annotations

import posixpath
import re
import shlex
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .llm import Usage
from .sandbox import WORKSPACE, Sandbox, SandboxFileError
from .tools import ToolError, resolve_path
from .verifier import pytest_summary

MAX_IMAGE_BYTES = 3_500_000
MAX_IMAGES = 3
SOURCE_EXTENSIONS = {".py", ".md", ".txt", ".json", ".toml", ".cfg", ".ini", ".html", ".css", ".js",
                     ".ts", ".csv", ".yaml", ".yml", ".sql", ".sh"}
MAX_FILE_CHARS = 30_000
MAX_SOURCE_CHARS = 120_000


# ---- structured outputs ------------------------------------------------------------------
class Requirement(BaseModel):
    id: str = Field(description='Short identifier such as "R1".')
    description: str = Field(description="One concrete, observable behaviour the result must have.")
    how_to_check: str = Field(description="How an automated test or a program run can show that it works.")


class Spec(BaseModel):
    """The planner's output: what will be built and how it will be judged."""

    title: str = Field(description="Short name for the project.")
    summary: str = Field(description="One or two sentences: what will be built, and with what technology.")
    assumptions: list[str] = Field(description="Decisions made where the request was vague.")
    requirements: list[Requirement] = Field(description="Between 3 and 8 acceptance requirements.")


class RequirementVerdict(BaseModel):
    id: str = Field(description="The requirement id, such as R1.")
    met: bool
    evidence: str = Field(description="What in the code, test results or program output shows this.")


class Review(BaseModel):
    """The reviewer's output."""

    requirements: list[RequirementVerdict] = Field(description="One verdict per acceptance requirement.")
    problems: list[str] = Field(description="Concrete problems to fix, most important first. Empty if none.")
    approved: bool = Field(description="True only if every requirement is met and the tests are meaningful.")


# ---- the submit tool ---------------------------------------------------------------------
SUBMIT_NAME = "submit_result"
SUBMIT_TOOL = {
    "name": SUBMIT_NAME,
    "description": (
        "Call this when the project is complete and you have run its tests and the program yourself. "
        "The harness then deletes the listed output files, re-runs test_command and run_command from "
        "scratch, and a reviewer checks every acceptance requirement. If anything fails you get the "
        "reasons back and can fix the problems and call this again."
    ),
    # Inputs stream as they are generated; the harness validates them (Submission below).
    "eager_input_streaming": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "test_command": {"type": "string",
                             "description": "Shell command that runs your tests, e.g. `python -m pytest -q tests`."},
            "run_command": {"type": "string",
                            "description": "Non-interactive shell command that shows the program working end to "
                                           "end, e.g. `python todo.py add milk && python todo.py list`."},
            "outputs": {"type": "array", "items": {"type": "string"},
                        "description": "Files run_command creates, relative to /workspace (e.g. chart.png). "
                                       "An empty list if it creates none."},
            "summary": {"type": "string", "description": "What you built and how to use it, in a few sentences."},
        },
        "required": ["test_command", "run_command", "outputs", "summary"],
        "additionalProperties": False,
    },
}


class Submission(BaseModel):
    model_config = ConfigDict(extra="ignore")
    test_command: str = Field(min_length=1)
    run_command: str = Field(min_length=1)
    outputs: list[str] = Field(default_factory=list)
    summary: str = ""


# ---- checking a submission ---------------------------------------------------------------
@dataclass
class CheckStep:
    name: str
    ok: bool
    detail: str


@dataclass
class CheckResult:
    passed: bool
    steps: list[CheckStep]
    test_output: str = ""
    run_output: str = ""
    review: Review | None = None
    # Same attribute names as VerificationResult, so reports and post-mortems treat both alike.
    tampered_files: list[str] = field(default_factory=list)
    hidden_passed: bool | None = None

    @property
    def summary(self) -> str:
        return ", ".join(f"{s.name}: {'ok' if s.ok else 'FAILED'}" for s in self.steps)

    @property
    def output(self) -> str:
        return self.feedback(rounds_left=None)

    def feedback(self, rounds_left: int | None) -> str:
        """What the builder is told when the submission is rejected."""
        lines = ["Your submission was checked and REJECTED."]
        lines += [f"- {s.name}: {'ok' if s.ok else 'FAILED'} ({s.detail})" for s in self.steps]
        failed = {s.name for s in self.steps if not s.ok}
        if "tests" in failed:
            lines.append(f"<test_output>\n{_tail(self.test_output, 5000)}\n</test_output>")
        if "run" in failed or any(n.startswith("output") for n in failed):
            lines.append(f"<run_output>\n{_tail(self.run_output, 4000)}\n</run_output>")
        if self.review is not None:
            unmet = [v for v in self.review.requirements if not v.met]
            if unmet:
                lines.append("Requirements the reviewer found unmet:")
                lines += [f"- {v.id}: {v.evidence}" for v in unmet]
            if self.review.problems:
                lines.append("Problems to fix:")
                lines += [f"- {p}" for p in self.review.problems]
        if rounds_left is not None:
            lines.append(f"Fix these, run the tests and the program again, then call submit_result. "
                         f"Submissions left in this attempt: {rounds_left}.")
        return "\n".join(lines)


def image_media_type(head: bytes) -> str | None:
    if head.startswith(b"\x89PNG"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"GIF8"):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return None


def tests_verdict(ok: bool, timed_out: bool, exit_code: int, output: str) -> tuple[bool, str]:
    """The tests pass only if the command succeeded AND at least one test really passed.
    Exit code 0 alone is not enough: a run where everything was skipped also exits 0."""
    if timed_out:
        return False, "timed out"
    line = pytest_summary(output)
    if line is not None:
        m = re.search(r"(\d+) passed", line)
        return ok and bool(m) and int(m.group(1)) > 0, line
    m = re.search(r"^Ran (\d+) tests?", output, re.MULTILINE)  # unittest
    if m:
        return ok and int(m.group(1)) > 0, f"unittest: ran {m.group(1)} tests, exit code {exit_code}"
    return False, f"no test results found in the output (exit code {exit_code}); run the tests with pytest"


def collect_sources(sandbox: Sandbox) -> list[tuple[str, str]]:
    """The project's text files, for the reviewer. Capped so a huge workspace cannot blow up the prompt."""
    files, total = [], 0
    for rel in sandbox.list_dir(WORKSPACE, max_depth=3):
        if rel.endswith("/") or posixpath.splitext(rel)[1].lower() not in SOURCE_EXTENSIONS:
            continue
        try:
            content, _ = sandbox.read_file(f"{WORKSPACE}/{rel}", MAX_FILE_CHARS)
        except SandboxFileError:
            continue
        if total + len(content) > MAX_SOURCE_CHARS:
            files.append((rel, "[omitted: the source size limit for the review was reached]"))
            continue
        total += len(content)
        files.append((rel, content))
    return files


def check_submission(
    *,
    sandbox: Sandbox,
    submission: Submission,
    spec: Spec,
    request: str,
    reviewer: Any,
    budget: Any,
    timeout_s: float,
) -> CheckResult:
    from .prompts import review_content  # local import: prompts imports this module's types

    steps: list[CheckStep] = []

    # 1. Delete the promised outputs, so the run below must really create them.
    output_paths: list[tuple[str, str]] = []
    for out in submission.outputs:
        try:
            path = resolve_path(out)
        except ToolError as e:
            steps.append(CheckStep(f"output {out}", False, str(e)))
            continue
        output_paths.append((out, path))
        sandbox.exec(f"rm -f -- {shlex.quote(path)}")
    sandbox.exec(f"rm -rf -- {WORKSPACE}/.pytest_cache")

    # 2. Re-run the agent's own tests.
    t = sandbox.exec(submission.test_command, timeout_s=timeout_s)
    test_output = (t.stdout + ("\n" + t.stderr if t.stderr else "")).strip()
    tests_ok, detail = tests_verdict(t.ok, t.timed_out, t.exit_code, test_output)
    steps.append(CheckStep("tests", tests_ok, detail))

    # 3. Re-run the program.
    r = sandbox.exec(submission.run_command, timeout_s=timeout_s)
    run_output = (r.stdout + ("\n" + r.stderr if r.stderr else "")).strip()
    steps.append(CheckStep("run", r.ok, "timed out" if r.timed_out else f"exit code {r.exit_code}"))

    # 4. Check the promised output files; keep images for the reviewer to look at.
    images: list[tuple[str, str, bytes]] = []
    for out, path in output_paths:
        st = sandbox.stat(path)
        if not st["exists"] or not st["is_file"] or st["size"] == 0:
            steps.append(CheckStep(f"output {out}", False, "missing or empty after the run"))
            continue
        media = image_media_type(st["head"])
        steps.append(CheckStep(f"output {out}", True, f"{st['size']:,} bytes" + (f", {media}" if media else "")))
        if media and st["size"] <= MAX_IMAGE_BYTES and len(images) < MAX_IMAGES:
            images.append((out, media, sandbox.read_bytes(path, MAX_IMAGE_BYTES)))

    result = CheckResult(passed=False, steps=steps, test_output=test_output, run_output=run_output)
    if not all(s.ok for s in steps):
        return result  # don't pay for a review of something that doesn't even run

    # 5. Independent review against the fixed checklist.
    content = review_content(
        request=request, spec=spec, submission=submission, files=collect_sources(sandbox),
        test_output=test_output, run_output=run_output, images=images,
    )
    try:
        review, usage = reviewer.review(content)
    except ValueError as e:  # includes pydantic's ValidationError; API errors propagate to the caller
        steps.append(CheckStep("review", False, f"the reviewer's verdict could not be read: {e}"))
        return result
    budget.add(Usage.from_api(usage))
    if review is None:
        steps.append(CheckStep("review", False, "the reviewer declined to give a verdict"))
        return result
    result.review = review
    verdicts = {v.id: v for v in review.requirements}
    missing = [r.id for r in spec.requirements if r.id not in verdicts]
    met = sum(1 for r in spec.requirements if r.id in verdicts and verdicts[r.id].met)
    review_ok = review.approved and not missing and met == len(spec.requirements)
    detail = f"{met}/{len(spec.requirements)} requirements met" + (f"; no verdict for {', '.join(missing)}" if missing else "")
    steps.append(CheckStep("review", review_ok, detail))
    result.passed = review_ok
    return result


def _tail(text: str, limit: int) -> str:
    return text if len(text) <= limit else "...\n" + text[-limit:]
