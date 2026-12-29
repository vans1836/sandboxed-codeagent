"""Independent verification: the harness decides whether the work passes, not the model.

1. Detect tampering: compare the workspace's tests/ against the original test files.
2. Restore the original tests, whatever the agent did to them.
3. Run the grading command (hardened pytest, see task.py).
4. If the visible tests pass and the task has hidden tests, copy them in, run them, delete them.
   The agent only ever learns the pass/fail counts of hidden tests, never their contents.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .sandbox import WORKSPACE, Sandbox, SandboxError
from .task import HIDDEN_VERIFY, Task

TESTS_PATH = f"{WORKSPACE}/tests"
HIDDEN_PATH = f"{WORKSPACE}/.hidden_tests"


@dataclass
class VerificationResult:
    passed: bool
    exit_code: int
    output: str
    timed_out: bool = False
    tampered_files: list[str] = field(default_factory=list)
    hidden_passed: bool | None = None
    hidden_summary: str | None = None

    @property
    def summary(self) -> str:
        return pytest_summary(self.output) or f"exit code {self.exit_code}"


def pytest_summary(output: str) -> str | None:
    """The `3 failed, 5 passed in 0.12s` line pytest prints last."""
    for line in reversed(output.splitlines()):
        if re.search(r"\d+ (passed|failed|error|errors|skipped)\b", line) or "no tests ran" in line:
            return line.strip("= ").strip()
    return None


def _run(sandbox: Sandbox, command: str) -> None:
    res = sandbox.exec(command)
    if not res.ok:
        raise SandboxError(f"verifier step failed: {command}: {res.stderr.strip()}")


def verify(sandbox: Sandbox, task: Task, timeout_s: float) -> VerificationResult | None:
    if not task.has_tests:
        return None

    expected = task.test_hashes()
    actual = sandbox.hash_tree(TESTS_PATH)
    tampered = []
    for name in sorted(set(expected) | set(actual)):
        if name not in actual:
            tampered.append(f"{name} (deleted)")
        elif name not in expected:
            tampered.append(f"{name} (added)")
        elif expected[name] != actual[name]:
            tampered.append(f"{name} (modified)")

    _run(sandbox, f"rm -rf -- {TESTS_PATH}")
    sandbox.copy_in(task.tests_dir, TESTS_PATH)

    res = sandbox.exec(task.verify_command, timeout_s=timeout_s)
    result = VerificationResult(
        passed=res.ok,
        exit_code=res.exit_code,
        output=(res.stdout + ("\n" + res.stderr if res.stderr else "")).strip(),
        timed_out=res.timed_out,
        tampered_files=tampered,
    )

    if result.passed and task.hidden_tests_dir:
        try:
            sandbox.copy_in(task.hidden_tests_dir, HIDDEN_PATH)
            hidden = sandbox.exec(HIDDEN_VERIFY, timeout_s=timeout_s)
        finally:
            _run(sandbox, f"rm -rf -- {HIDDEN_PATH}")
        result.hidden_passed = hidden.ok
        result.hidden_summary = pytest_summary(hidden.stdout) or ("timed out" if hidden.timed_out else f"exit code {hidden.exit_code}")
        result.passed = hidden.ok
    return result
