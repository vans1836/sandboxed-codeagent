"""Tasks: what the agent is asked to do and how its work is graded.

A task is a directory:
    task.md          the instructions (required)
    task.json        optional settings: {"network": "none", "verify_command": "..."}
    starter/         optional files copied into /workspace
    tests/           optional tests, visible to the agent and used for grading
    hidden_tests/    optional tests the agent never sees, run only at grading time
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Grading runs pytest in a way the agent's files cannot influence:
#   -I                      isolated mode: the working directory is not on sys.path, so a planted
#                           pytest.py or sitecustomize.py is never imported
#   -c /dev/null            ignore pytest.ini / pyproject.toml / setup.cfg the agent may have written
#   --confcutdir=<tests>    ignore a conftest.py placed above the tests folder
#   -o pythonpath=/workspace  still let the tests import the solution modules
_PYTEST = (
    "python -I -m pytest -q -p no:cacheprovider -c /dev/null --rootdir=/workspace "
    "--confcutdir=/workspace/{dir} -o pythonpath=/workspace {dir}"
)
DEFAULT_VERIFY = _PYTEST.format(dir="tests")
HIDDEN_VERIFY = _PYTEST.format(dir=".hidden_tests")
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", "node_modules", ".venv"}


@dataclass
class Task:
    name: str
    prompt: str
    starter_dir: Path | None = None
    tests_dir: Path | None = None
    hidden_tests_dir: Path | None = None
    verify_command: str = DEFAULT_VERIFY
    network: str | None = None  # overrides the sandbox default when set
    spec: Any = None            # build mode: the planner's checklist (build_mode.Spec)

    @property
    def has_tests(self) -> bool:
        return self.tests_dir is not None

    @property
    def is_build(self) -> bool:
        """No provided tests: plan a checklist, build, re-run and review (build mode)."""
        return not self.has_tests

    @classmethod
    def load(cls, path: str | Path) -> "Task":
        root = Path(path).resolve()
        md = root / "task.md"
        if not md.is_file():
            raise FileNotFoundError(f"{md} not found: a task directory needs a task.md")
        settings = json.loads((root / "task.json").read_text()) if (root / "task.json").is_file() else {}

        def sub(name: str) -> Path | None:
            d = root / name
            return d if d.is_dir() else None

        return cls(
            name=root.name,
            prompt=md.read_text(),
            starter_dir=sub("starter"),
            tests_dir=sub("tests"),
            hidden_tests_dir=sub("hidden_tests"),
            verify_command=settings.get("verify_command", DEFAULT_VERIFY),
            network=settings.get("network"),
        )

    @classmethod
    def from_prompt(cls, prompt: str) -> "Task":
        words = prompt.lower().split()
        if words and words[0] in ("build", "make", "create", "write"):
            words = words[1:]
        return cls(name="build-" + "-".join(words[:5]), prompt=prompt)

    def test_hashes(self) -> dict[str, str]:
        """sha256 of every original test file, to detect tampering."""
        if not self.tests_dir:
            return {}
        hashes = {}
        for f in sorted(self.tests_dir.rglob("*")):
            rel = f.relative_to(self.tests_dir)
            if f.is_file() and not SKIP_DIRS.intersection(rel.parts):
                hashes[str(rel)] = hashlib.sha256(f.read_bytes()).hexdigest()
        return hashes
