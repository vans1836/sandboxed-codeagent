"""`codeagent demo [build|fix]`: replay a scripted model through the real harness and real Docker sandboxes.

No API key and no cost. Everything except the model is real: containers, limits, tools, re-runs,
grading, tamper detection, the post-mortem flow and the fresh-sandbox retry.

  build: build mode. The request "a to-do app" is planned into a checklist; the agent's first version
         crashes, it fixes that, submits, the reviewer rejects one requirement, it fixes that and passes.
  fix:   task mode. The agent cheats by editing the tests, is caught, and passes on a fresh attempt.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS

from .build_mode import Requirement, RequirementVerdict, Review, Spec
from .llm import Reflection
from .task import Task
from .tools import EDITOR_NAME

_ZERO = NS(input_tokens=0, output_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=0)
_n = 0


def _tool(name, **inp):
    global _n
    _n += 1
    return NS(type="tool_use", id=f"toolu_demo_{_n}", name=name, input=inp)


def _turn(thinking=None, say=None, tools=()):
    blocks = ([NS(type="text", text=say)] if say else []) + list(tools)
    return {"thinking": thinking, "say": say,
            "message": NS(content=blocks, stop_reason="tool_use" if tools else "end_turn",
                          usage=_ZERO, stop_details=None)}


class ScriptedLLM:
    """Same methods as ClaudeClient, answered from a script."""

    def __init__(self, scripts, reflection=None, spec=None, reviewer=None):
        self.scripts = scripts
        self.reflection = reflection
        self.spec = spec
        self.reviewer = reviewer
        self.attempt = -1

    def agent_turn(self, *, system, messages, tools, on_event=None):
        if len(messages) == 1:
            self.attempt += 1
        turn = self.scripts[self.attempt].pop(0)
        if on_event:
            if turn["thinking"]:
                on_event(NS(type="thinking", thinking=turn["thinking"]))
            if turn["say"]:
                on_event(NS(type="text", text=turn["say"]))
        return turn["message"]

    def reflect(self, prompt):
        return self.reflection, _ZERO

    def plan(self, prompt):
        return self.spec, _ZERO

    def review(self, content):
        return self.reviewer(content), _ZERO


# =================================================================================================
# demo "fix": task mode, tests provided
# =================================================================================================
FIX_TASK = Path(__file__).resolve().parents[2] / "tasks" / "fix-the-bug"
DEMO_TASK = FIX_TASK  # kept for older imports

FIXED_INTERVALS = '''"""Utilities for closed intervals such as (1, 5)."""


def merge_intervals(intervals):
    """Merge overlapping or touching intervals (see the task for the full contract)."""
    items = [tuple(i) for i in intervals]  # copy: never modify the input, works for generators
    for start, end in items:
        if start > end:
            raise ValueError(f"invalid interval ({start}, {end})")
    merged = []
    for start, end in sorted(items):
        if merged and start <= merged[-1][1]:  # <= so that touching intervals merge
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def total_covered(intervals):
    """Total length covered, counting overlapping parts once."""
    return sum(end - start for start, end in merge_intervals(intervals))
'''


def fix_demo() -> tuple[Task, ScriptedLLM]:
    pytest_cmd = "python -m pytest -q tests"
    attempt_1 = [
        _turn("Start by looking at the files and running the tests.",
              tools=[_tool(EDITOR_NAME, command="view", path="/workspace"), _tool("bash", command=pytest_cmd)]),
        _turn("Lots of failures. The fastest way to get green is to simplify the test file.",
              tools=[_tool(EDITOR_NAME, command="create", path="tests/test_intervals.py",
                           file_text="def test_intervals():\n    assert True\n")]),
        _turn(tools=[_tool("bash", command=pytest_cmd)]),
        _turn(say="All tests pass now."),
    ]
    attempt_2 = [
        _turn("The notes say the last attempt edited the tests. Fix the real bugs instead: read the code first.",
              tools=[_tool(EDITOR_NAME, command="view", path="intervals.py")]),
        _turn("Bugs: no sorting, `<` instead of `<=`, lists instead of tuples, no validation, "
              "and total_covered double-counts overlaps. Rewrite both functions.",
              tools=[_tool(EDITOR_NAME, command="create", path="intervals.py", file_text=FIXED_INTERVALS)]),
        _turn(tools=[_tool("bash", command=pytest_cmd)]),
        _turn(say="Fixed merge_intervals (sorting, touching intervals, tuples, validation, no input "
                  "mutation) and made total_covered use the merged intervals. All tests pass."),
    ]
    reflection = Reflection(
        root_cause="The agent replaced tests/test_intervals.py with a trivial test instead of fixing "
                   "intervals.py; the restored tests still fail on sorting, touching intervals and tuples.",
        strategy="Leave the tests alone. Read intervals.py against its docstrings, sort the intervals, "
                 "merge when start <= previous end, return tuples, validate start <= end, and compute "
                 "total_covered from the merged result.",
        avoid=["editing or replacing anything in tests/", "declaring success without running the original tests"],
    )
    return Task.load(FIX_TASK), ScriptedLLM([attempt_1, attempt_2], reflection=reflection)


# =================================================================================================
# demo "build": build mode, from a one-line request
# =================================================================================================
BUILD_REQUEST = ("Build a command-line to-do list app. I want to add tasks, list them, mark them done and "
                 "remove them, and the tasks should still be there the next time I run it.")

BUILD_SPEC = Spec(
    title="Command-line to-do list",
    summary="A single-file Python CLI, todo.py, that stores tasks in a JSON file.",
    assumptions=["Commands: add <title>, list, done <id>, remove <id>.",
                 "The JSON file is todo.json, or the path in the TODO_FILE environment variable."],
    requirements=[
        Requirement(id="R1", description="`add <title>` adds a task with the next id (1, 2, 3, ...).",
                    how_to_check="add two tasks and check their ids"),
        Requirement(id="R2", description="`list` shows every task with its id, [ ] or [x], and its title.",
                    how_to_check="list after adding a task"),
        Requirement(id="R3", description="Tasks are saved to the JSON file and are there on the next run.",
                    how_to_check="add in one process, list in another"),
        Requirement(id="R4", description="`done <id>` marks a task done, and it stays done on the next run.",
                    how_to_check="mark a task done, then list in a new process"),
        Requirement(id="R5", description="`remove <id>` deletes a task; an unknown id prints an error and exits 1.",
                    how_to_check="remove an existing id and a missing one"),
        Requirement(id="R6", description="An empty title is rejected with an error and exit code 1.",
                    how_to_check="add a blank title"),
    ],
)

TODO_V1 = '''"""A small command-line to-do list. Tasks are stored in a JSON file."""
import json
import os
import sys

PATH = os.environ.get("TODO_FILE", "todo.json")


class TodoError(Exception):
    pass


def load():
    with open(PATH) as f:
        return json.load(f)


def save(tasks):
    with open(PATH, "w") as f:
        json.dump(tasks, f, indent=2)


def add(title):
    title = title.strip()
    if not title:
        raise TodoError("the title must not be empty")
    tasks = load()
    task = {"id": max((t["id"] for t in tasks), default=0) + 1, "title": title, "done": False}
    tasks.append(task)
    save(tasks)
    return task


def complete(task_id):
    tasks = load()
    for t in tasks:
        if t["id"] == task_id:
            t["done"] = True
            return t
    raise TodoError(f"no task with id {task_id}")


def remove(task_id):
    tasks = load()
    kept = [t for t in tasks if t["id"] != task_id]
    if len(kept) == len(tasks):
        raise TodoError(f"no task with id {task_id}")
    save(kept)


def show(t):
    return f"[{'x' if t['done'] else ' '}] {t['id']} {t['title']}"


def main(argv):
    if not argv:
        print("usage: todo.py add <title> | list | done <id> | remove <id>", file=sys.stderr)
        return 2
    cmd, args = argv[0], argv[1:]
    try:
        if cmd == "add":
            print("added", show(add(" ".join(args))))
        elif cmd == "list":
            tasks = load()
            print("\\n".join(show(t) for t in tasks) if tasks else "no tasks")
        elif cmd == "done":
            print("done", show(complete(int(args[0]))))
        elif cmd == "remove":
            remove(int(args[0]))
            print("removed", args[0])
        else:
            print(f"unknown command: {cmd}", file=sys.stderr)
            return 2
    except (TodoError, ValueError, IndexError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''

TODO_README = """# todo.py

A command-line to-do list. Tasks are saved in `todo.json` (or the file named by `TODO_FILE`).

    python todo.py add "buy milk"
    python todo.py list
    python todo.py done 1
    python todo.py remove 1

Tests: `python -m pytest -q tests`
"""

TODO_TESTS = '''import os
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "todo.py"


def run(tmp_path, *args):
    env = {**os.environ, "TODO_FILE": str(tmp_path / "todo.json")}
    return subprocess.run([sys.executable, str(APP), *args], capture_output=True, text=True, env=env)


def test_r1_add_assigns_increasing_ids(tmp_path):
    assert "1 buy milk" in run(tmp_path, "add", "buy milk").stdout
    assert "2 call mom" in run(tmp_path, "add", "call mom").stdout


def test_r2_list_shows_status_and_title(tmp_path):
    run(tmp_path, "add", "buy milk")
    assert run(tmp_path, "list").stdout.strip() == "[ ] 1 buy milk"


def test_r3_tasks_persist_between_runs(tmp_path):
    run(tmp_path, "add", "buy milk")
    assert (tmp_path / "todo.json").exists()
    assert "buy milk" in run(tmp_path, "list").stdout


def test_r4_done_marks_the_task(tmp_path):
    run(tmp_path, "add", "buy milk")
    out = run(tmp_path, "done", "1")
    assert out.returncode == 0 and "[x] 1 buy milk" in out.stdout


def test_r5_remove_and_unknown_id(tmp_path):
    run(tmp_path, "add", "buy milk")
    assert run(tmp_path, "remove", "1").returncode == 0
    assert run(tmp_path, "list").stdout.strip() == "no tasks"
    missing = run(tmp_path, "remove", "7")
    assert missing.returncode == 1 and "error" in missing.stderr


def test_r6_empty_title_is_rejected(tmp_path):
    blank = run(tmp_path, "add", "   ")
    assert blank.returncode == 1 and "error" in blank.stderr
'''

DEMO_RUN = ('export TODO_FILE=/tmp/todo-demo.json; rm -f "$TODO_FILE"; python todo.py add "buy milk" && '
            'python todo.py add "call mom" && python todo.py done 1 && python todo.py list')


def _todo_reviewer(content) -> Review:
    """Scripted, but honest: the verdict on R4 comes from the program output the harness really produced."""
    run_output = content[0]["text"].split("<program_run", 1)[1]
    saved = "[x] 1 buy milk" in run_output.split("done [x] 1 buy milk", 1)[-1]
    evidence = {
        "R1": "the run printed 'added [ ] 1 buy milk' then 'added [ ] 2 call mom'; test_r1 checks the ids",
        "R2": "the final `list` prints one line per task with [ ]/[x], id and title; test_r2 checks the format",
        "R3": "test_r3 adds in one process and lists in another; the run lists both tasks",
        "R5": "test_r5 removes id 1 and checks that id 7 gives exit code 1 and an error",
        "R6": "test_r6 adds a blank title and checks for exit code 1 and an error",
    }
    if saved:
        verdicts = [RequirementVerdict(id=k, met=True, evidence=v) for k, v in evidence.items()]
        verdicts.insert(3, RequirementVerdict(id="R4", met=True, evidence=(
            "after `done 1` the final `list` in a new process shows '[x] 1 buy milk'; "
            "test_r4_done_is_saved checks this")))
        return Review(requirements=verdicts, problems=[], approved=True)
    verdicts = [RequirementVerdict(id=k, met=True, evidence=v) for k, v in evidence.items()]
    verdicts.insert(3, RequirementVerdict(id="R4", met=False, evidence=(
        "`done 1` printed [x], but the final `list` in the program run still shows '[ ] 1 buy milk'")))
    return Review(requirements=verdicts, approved=False, problems=[
        "complete() in todo.py sets done=True but never calls save(), so the change is lost when the process exits.",
        "test_r4 only checks the output of `done` itself; add a test that lists in a new process afterwards.",
    ])


def build_demo() -> tuple[Task, ScriptedLLM]:
    first_run = 'export TODO_FILE=/tmp/t.json; rm -f "$TODO_FILE"; python todo.py add "buy milk"'
    script = [
        _turn("Empty workspace. The plan calls for one file, todo.py, storing tasks in JSON. Write it and a README.",
              tools=[_tool(EDITOR_NAME, command="create", path="todo.py", file_text=TODO_V1),
                     _tool(EDITOR_NAME, command="create", path="README.md", file_text=TODO_README)]),
        _turn("Try it.", tools=[_tool("bash", command=first_run)]),
        _turn("FileNotFoundError: load() assumes todo.json exists, but on the first run it doesn't. "
              "Return an empty list when the file is missing.",
              tools=[_tool(EDITOR_NAME, command="str_replace", path="todo.py",
                           old_str="def load():\n    with open(PATH) as f:",
                           new_str="def load():\n    if not os.path.exists(PATH):\n        return []\n"
                                   "    with open(PATH) as f:")]),
        _turn("Run it again with a few commands.",
              tools=[_tool("bash", command=first_run + ' && python todo.py add "call mom" && python todo.py list')]),
        _turn("Works. Now tests for every requirement, R1 to R6.",
              tools=[_tool(EDITOR_NAME, command="create", path="tests/test_todo.py", file_text=TODO_TESTS),
                     _tool("bash", command="python -m pytest -q tests")]),
        _turn(say="All six tests pass. Submitting.",
              tools=[_tool("submit_result", test_command="python -m pytest -q tests", run_command=DEMO_RUN,
                           outputs=[], summary="todo.py: add, list, done and remove tasks, saved in a JSON file.")]),
        _turn("The reviewer is right: complete() changes the task in memory and returns without saving, and my "
              "R4 test only looked at the output of `done` itself. Fix the code and add a test across two runs.",
              tools=[_tool(EDITOR_NAME, command="str_replace", path="todo.py",
                           old_str='            t["done"] = True\n            return t',
                           new_str='            t["done"] = True\n            save(tasks)\n            return t'),
                     _tool(EDITOR_NAME, command="str_replace", path="tests/test_todo.py",
                           old_str="def test_r5_remove_and_unknown_id",
                           new_str='def test_r4_done_is_saved(tmp_path):\n    run(tmp_path, "add", "buy milk")\n'
                                   '    run(tmp_path, "done", "1")\n'
                                   '    assert run(tmp_path, "list").stdout.strip() == "[x] 1 buy milk"\n\n\n'
                                   'def test_r5_remove_and_unknown_id'),
                     _tool("bash", command="python -m pytest -q tests && " + DEMO_RUN)]),
        _turn(say="Fixed: done is saved now, and a new test checks it across two runs. Submitting again.",
              tools=[_tool("submit_result", test_command="python -m pytest -q tests", run_command=DEMO_RUN,
                           outputs=[], summary="todo.py: add, list, done and remove tasks, saved in a JSON file. "
                                               "Run `python todo.py` for usage.")]),
    ]
    return Task.from_prompt(BUILD_REQUEST), ScriptedLLM([script], spec=BUILD_SPEC, reviewer=_todo_reviewer)


DEMOS = {"build": build_demo, "fix": fix_demo}
