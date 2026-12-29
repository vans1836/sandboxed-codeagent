# codeagent: a self-correcting coding agent in a locked-down sandbox

Tell `codeagent` what to build. Claude plans it as a checklist, writes the code, and runs it inside a
locked-down Docker container. When something breaks, it fixes it. The harness then re-runs everything from
scratch and has every requirement reviewed, instead of trusting the model's word. If an attempt still
fails, it writes a post-mortem and starts again in a **fresh** sandbox with those lessons, up to 3 attempts.

```
$ codeagent build "a command-line to-do list app; tasks should be saved between runs"
╭─ plan: Command-line to-do list ─────────────────────────────────────────╮
│ Acceptance checklist (fixed before any code is written):                │
│   R1  `add <title>` adds a task with the next id                        │
│   R4  `done <id>` marks a task done, and it stays done on the next run  │
│   ...                                                                   │
╰─────────────────────────────────────────────────────────────────────────╯
  ✎ create /workspace/todo.py (81 lines)
  $ python todo.py add "buy milk" -> exit 1
      FileNotFoundError: [Errno 2] No such file or directory: '/tmp/t.json'
  ✎ str_replace /workspace/todo.py (line 13)              <- fixes its own error
  $ python -m pytest -q tests -> exit 0
  ▶ submission 1: the harness re-runs everything from scratch
    ✔ tests: 6 passed    ✔ run: exit code 0    ✘ review: 5/6 requirements met
      ✘ R4  `done 1` printed [x], but the final `list` still shows '[ ] 1 buy milk'
  ✎ str_replace /workspace/todo.py (line 40)              <- fixes what the reviewer found
  ▶ submission 2: ✔ tests: 7 passed  ✔ run  ✔ review: 6/6 requirements met
result: PASSED · try it: cd runs/.../solution && python todo.py list
```
(Shortened output of `codeagent demo build`, which replays a scripted model through the real sandbox, with no API key and no cost.)

## Two modes

| | `codeagent build "<request>"` | `codeagent run tasks/<task>` |
|---|---|---|
| Input | a request in plain English | a task folder with tests (and optional hidden tests) |
| Graded by | the agent's own tests and program, **re-run by the harness**, then an independent reviewer against a checklist fixed before coding | the task's own tests, restored and run with hardened pytest |
| Example | "a to-do app", "chart my spending from a CSV", "a Flask URL shortener" | `tasks/lru-cache`, `tasks/expression-evaluator` |

## Highlights

- **Plan before code.** A planner call turns the request into 3 to 8 testable acceptance requirements
  (structured output). The checklist is fixed up front, so the agent can't move the goalposts later.
- **Check, don't trust.** When the agent submits, the harness deletes the promised output files,
  re-runs its tests and its program from scratch, and checks that the outputs really appear. A
  separate reviewer call grades every requirement against the code, the real output and any **images
  the program produced** (vision: it looks at the chart). A test run with no passing tests is rejected.
- **Sandboxed execution**, one container per attempt: no network, 1 CPU, 512 MB RAM with no swap,
  128 processes, a 128 MB disk quota, read-only root filesystem, non-root user, all Linux
  capabilities dropped, a 30 s limit per command that kills the whole process group, and output
  truncated to head and tail. Common libraries (pandas, matplotlib, Flask, FastAPI, ...) are preinstalled.
- **Three layers of recovery**: tool errors go straight back to the model; a rejected submission or
  failed grading becomes feedback within the attempt; and an exhausted attempt triggers a post-mortem
  plus a fresh sandbox.
- **Grading the model can't game** (task mode): the original tests are restored before every run,
  edits to them are detected, and pytest runs with flags that ignore planted `conftest.py`,
  `pytest.ini` and `pytest.py` files. Optional hidden tests report only pass/fail counts.
- **Stuck detection** (idea from OpenHands): repeated identical or failing actions trigger a nudge,
  then end the attempt so the recovery path takes over.
- **Failure classification**: only failures a retry can fix are retried. Transient API errors back
  off, bad credentials stop immediately, and an exhausted budget stops the run.
- **Cost and time caps**: steps per attempt, wall-clock limits per attempt and per run, and a dollar
  cap for the run that covers the planner, the builder, the reviewer and the post-mortems.
- **Observability**: every model call, tool call, check and post-mortem is written to
  `runs/<id>/trace.jsonl`, with `spec.json`, `summary.json` and the exported solution next to it.
- **Current Claude API features**: Claude Opus 5.5 with adaptive thinking and per-call effort, Claude's
  built-in bash and text-editor tools, a custom tool with eager input streaming, streaming responses,
  automatic prompt caching, a server-side fallback model, structured outputs (Pydantic schemas) for the
  plan, the review and the post-mortem, and image input for the reviewer.

## Architecture

```mermaid
flowchart LR
    CLI[codeagent CLI] --> O[Orchestrator<br/>recovery loop, max 3 attempts]
    O -->|build mode, once| P[Planner<br/>acceptance checklist] --> C
    O -->|fresh per attempt| S[(Docker sandbox)]
    O --> A[Agent loop<br/>self-correction]
    A <-->|stream| C[Claude API]
    A --> T[Tools: bash, editor, submit_result] --> S
    A -->|submit_result| K[Checker<br/>re-run tests + program,<br/>check outputs] --> S
    K --> RV[Reviewer<br/>code + output + images] --> C
    A -->|task mode: done| V[Verifier<br/>restore tests, run pytest] --> S
    O -->|on failure| R[Post-mortem<br/>structured output] --> C
    A & O --> TR[trace.jsonl]
```

Full design, security model and trade-offs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Requirements: Docker Desktop and Python 3.10+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

codeagent doctor        # checks Docker, the sandbox image and credentials
codeagent demo          # build mode with a scripted model: no API key needed
codeagent demo fix      # task mode: the agent cheats, is caught, and recovers
```

Live runs need a Claude API account (platform.claude.com; a Claude Pro subscription does not
include API access):

```bash
ant auth login          # or: export ANTHROPIC_API_KEY=...
codeagent build "a command-line to-do list app that saves tasks to a JSON file"
codeagent build "read expenses.csv (date, category, amount), make up sample data, and save a bar chart of spending per month to chart.png" --open
codeagent build "a Flask REST API for to-do items with SQLite, tested with Flask's test client"
codeagent run tasks/expression-evaluator --max-cost 2 --verbose
```

Every limit is a flag: `codeagent build --help`. The finished project is in `runs/<id>/solution/`.

## Tasks (task mode)

A task is a folder with `task.md`, plus optional `starter/`, `tests/`, `hidden_tests/` and `task.json`.
A task without tests runs in build mode.

| Task | What it tests |
|---|---|
| `tasks/lru-cache` | Build from scratch, including an O(1) performance requirement |
| `tasks/fix-the-bug` | Fix five bugs in existing code |
| `tasks/expression-evaluator` | A parser with edge cases, plus hidden tests including 600 random expressions |

## Tests

```bash
pytest                                     # everything (Docker tests are skipped if Docker is off)
pytest -m "not docker"                     # offline only, about 3 seconds
```

| Suite | What it covers |
|---|---|
| `test_build_mode.py` | Plan, build, re-run and review; the reviewer gets the real image; rejections are fed back and fixed; crashing programs aren't reviewed; skipped-only tests, missing outputs and missing verdicts are rejected |
| `test_orchestrator.py` | Recovery path, feedback loop, test tampering, stuck agents, budget cap, fatal vs transient API errors, with a scripted fake Claude |
| `test_llm_request.py` | The exact HTTP requests sent to the Claude API (agent turn, plan, review with an image, post-mortem) and parsing of streamed responses (mock transport) |
| `test_tools.py`, `test_stuck_and_helpers.py` | The editor and bash tools, path confinement, stuck detection, safe archive extraction |
| `test_docker_sandbox.py` | Each guardrail is attacked in a real container: network, memory, fork floods, timeouts, read-only filesystem, disk quota, symlink leaks |
| `test_tasks_docker.py` | Reference solutions pass and starters fail; three cheating techniques are neutralised; a full two-attempt recovery and a build-mode run with a real matplotlib chart, in real Docker |

## Project layout

```
src/codeagent/
  orchestrator.py   recovery loop: planning, attempts, failure classification, post-mortems, backoff
  agent.py          self-correction loop: model turn -> tools -> check/verify -> feedback
  build_mode.py     plan and review schemas, the submit_result tool, the checker
  verifier.py       task mode: tamper detection, test restore, hardened pytest, hidden tests
  sandbox.py        Docker sandbox and its limits, safe import/export of files
  sandbox_image/    Dockerfile + helper.py (runs inside the container)
  tools.py          Claude's bash and text-editor tools, executed in the sandbox
  stuck.py          loop detection
  llm.py            Claude API client: agent turns, plan, review, post-mortem, cost accounting
  prompts.py        every piece of text the model sees
  trace.py, console.py, cli.py, demo.py
tasks/              sample tasks
tests/              unit, contract and Docker integration tests
```

## Credits

- Stuck-detection patterns adapted from [OpenHands](https://github.com/OpenHands/software-agent-sdk) (MIT licence).
- Retry with lessons follows the idea of *Reflexion: Language Agents with Verbal Reinforcement Learning* (Shinn et al., 2023).
