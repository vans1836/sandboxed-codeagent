# Architecture

## 1. Goal

Run an LLM coding agent **autonomously and safely**:

- The agent may write and execute any code, so that code must be contained.
- "Done" is decided by the harness, never by the model's own claim.
- Failures must be recovered from automatically, but only when a retry can actually help.
- Every run is bounded in time, compute and money, and leaves a full trace.

It works in two modes:
- **Build mode** (`codeagent build "<request>"`): a free-form request such as "a to-do app". No tests
  exist, so the harness creates a fixed checklist first, then re-runs and reviews the result (section 5).
- **Task mode** (`codeagent run tasks/<task>`): a task with its own tests, which decide pass or fail (section 6).

Non-goals for v1: multi-agent workflows, editing real repositories, a web interface.

## 2. Components

```mermaid
flowchart TB
    subgraph Host
        CLI[cli.py] --> ORCH[orchestrator.py<br/>recovery loop]
        ORCH --> AGENT[agent.py<br/>self-correction loop]
        AGENT --> LLM[llm.py<br/>ClaudeClient]
        AGENT --> TOOLS[tools.py<br/>bash + editor]
        AGENT --> STUCK[stuck.py]
        AGENT --> VER[verifier.py<br/>task mode]
        AGENT --> BM[build_mode.py<br/>checker, task-free mode]
        ORCH --> TRACE[trace.py<br/>trace.jsonl]
        TOOLS & VER & BM --> SBX[sandbox.py<br/>DockerSandbox]
    end
    LLM <-->|HTTPS, streaming| API[Claude API]
    SBX -->|docker exec| HELPER
    subgraph Container[Sandbox container: no network, read-only root, non-root]
        HELPER[helper.py] --> WS[/workspace tmpfs, 128 MB/]
    end
```

Every component depends on interfaces, not implementations. `Sandbox` is a Protocol (a Docker
implementation exists; an E2B or Firecracker backend would implement the same 10 methods). The
model client has four methods, `agent_turn`, `plan`, `review` and `reflect`, which is what lets
tests (and `codeagent demo`) swap in a scripted fake.

## 3. Control flow: three nested loops

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant S as Sandbox
    participant A as Agent loop
    participant C as Claude
    participant V as Verifier
    loop attempt 1..3
        O->>S: start a fresh container, copy in starter files and tests
        O->>A: run_attempt(lessons so far)
        loop until done or a limit is hit
            A->>C: messages (append-only history)
            C-->>A: thinking + text + tool calls
            A->>S: execute each tool call
            S-->>A: output, exit code (errors go back to the model: layer 1)
            Note over A: stuck? nudge once, then end the attempt
            alt task mode: model ends its turn
                A->>V: verify
                V->>S: detect tampering, restore tests, run hardened pytest
                V-->>A: pass, or failure output fed back (layer 2)
            else build mode: model calls submit_result
                A->>S: delete outputs, re-run tests and program, check outputs
                A->>C: reviewer: checklist + code + output + images
                A-->>A: pass, or reasons fed back as the tool result (layer 2)
            end
        end
        A-->>O: AttemptResult(status)
        O->>O: classify failure: retry? post-mortem?
        O->>C: post-mortem (structured output) (layer 3)
        O->>S: destroy container
    end
```

### Failure taxonomy and retry policy

| Status | Meaning | Retry? | Post-mortem first? |
|---|---|---|---|
| `passed` | Task mode: graded tests pass. Build mode: re-run checks and the review pass | no, done | n/a |
| `tests_failed` | Task mode: agent said "done" N times, grading kept failing | yes | yes |
| `checks_failed` | Build mode: N submissions rejected, or the agent never submitted | yes | yes |
| `step_limit` | Used all model turns | yes | yes |
| `timeout` | Attempt wall-clock exceeded | yes | yes |
| `stuck` | Looping, even after a nudge | yes | yes |
| `refused` | The model (and its fallback) declined | yes | no |
| `sandbox_error` | Infrastructure broke (Docker failed or hung) | yes | no: not the agent's fault |
| `api_error` | 429/5xx/connection error that persisted after the SDK's own retries, or context overflow | yes, after exponential backoff with jitter | no |
| `budget_exceeded` | Cost cap reached | **no**: retrying only spends more | no |
| fatal (`error`) | Bad API key, permission denied, invalid request | **no**: stop immediately | no |

Retries happen at three levels, each with its own job:
1. **SDK**: transient HTTP errors are retried with exponential backoff (`max_retries=4`).
2. **Within an attempt**: tool errors and failed grading are fed back so the model fixes them in context.
3. **Across attempts**: a fresh sandbox and a fresh conversation, carrying only the distilled lessons.

**Why start fresh instead of continuing?** After many failed edits the context is long and the
model tends to stick with its broken approach. A clean start with a short post-mortem (the
Reflexion pattern) gets it out of that rut, and the fresh container guarantees no leftover state
from the failed attempt.

**Before giving up on a limit, check once.** When an attempt ends on the step limit, timeout,
budget or stuck detection, the verifier runs once more: the agent may have finished without
saying so. In build mode the last submission is re-checked, if there was one and budget remains.

## 4. Sandbox security model

**Threat model:** everything the model produces is untrusted: commands, file contents, file paths,
and the files it leaves behind. The model is not assumed malicious, but it can be wrong, it can be
manipulated by content it reads, and it optimises for passing tests.

| Control | Mechanism | What it stops |
|---|---|---|
| No network | `--network none` | Data exfiltration, downloading tools, attacks on other hosts |
| CPU | `--cpus 1` | Starving the host |
| Memory | `--memory 512m --memory-swap 512m` | Memory exhaustion (the process is OOM-killed and the model is told) |
| Processes | `--pids-limit 128` | Fork bombs |
| Disk | `/workspace` is a tmpfs with `size=128m` | Filling the host disk |
| Immutable image | `--read-only` root filesystem | Tampering with tools, the helper or the system |
| Privileges | `--user 1000`, `--cap-drop ALL`, `no-new-privileges` | Privilege escalation inside the container |
| Time | In-container timeout kills the **process group**; background jobs are reaped after every command; a host-side backstop destroys a wedged container | Infinite loops, orphaned servers |
| Output | Head and tail truncation inside the container | Gigabytes of output flooding host memory or the model's context |
| Host file access | **The host never opens sandbox files.** All file operations run inside the container through `helper.py` | Symlink attacks (`ln -s ~/.ssh /workspace/x`) |
| Export | `safe_extract` writes only plain files; skips symlinks, hardlinks, absolute paths and `..` | Path traversal when copying the solution out |
| Lifecycle | One container per attempt, `--rm`, labelled; `codeagent cleanup` removes strays | State leaking between attempts, orphaned containers |

**Known limits, and the upgrade path:**
- Containers share the host kernel. For hostile code, set `--runtime runsc` (gVisor) or use
  microVMs (Firecracker, which is what E2B uses).
- The network is all-or-nothing. An allowlist (for example only PyPI) needs an egress proxy.
- `bash` is unrestricted *inside* the container. That is deliberate: the container is the boundary,
  and command blocklists are easy to bypass.

## 5. Build mode: grading when nobody wrote tests

"Build me a to-do app" comes with no tests, and an agent that grades itself will happily say "done".
Four separate roles, each with a narrow job:

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant P as Planner (Claude)
    participant A as Builder (agent loop)
    participant K as Checker (harness)
    participant R as Reviewer (Claude)
    O->>P: request
    P-->>O: Spec: summary, assumptions, R1..Rn (structured output, fixed from now on)
    loop attempt 1..3, fresh sandbox
        O->>A: request + checklist (+ lessons)
        loop write, run, fix
            A->>A: bash / editor in the sandbox, errors come straight back
        end
        A->>K: submit_result(test_command, run_command, outputs, summary)
        K->>K: delete outputs, re-run tests, re-run program, check outputs exist (image magic bytes)
        alt a mechanical check failed
            K-->>A: rejected, with the real output (no review is paid for)
        else all ran
            K->>R: checklist + source files + real test and run output + images
            R-->>K: verdict per requirement, problems, approved (structured output)
            K-->>A: accepted, or the unmet requirements and problems
        end
    end
```

| Rule | Why |
|---|---|
| The checklist is written **before** any code, by a separate call, and never changes | The builder can't redefine success to match what it built |
| The harness deletes promised outputs, then re-runs the commands itself | "It worked when I ran it" is not evidence; leftover files can't pass for new ones |
| At least one test must pass; skipped-only or empty runs are rejected | Exit code 0 alone can be produced by tests that check nothing |
| Mechanical checks run before the review | A crashing program fails cheaply, without a model call |
| The reviewer sees the real output and the images, not the builder's description | The builder's summary is a claim; the reviewer judges evidence |
| Every requirement needs a verdict, and `approved` must agree | A reviewer that skips a requirement doesn't pass it by accident |
| Only `submit_result` ends the work; ending the turn gets a reminder, then fails | No silent "I'm done" without being checked |

**Limits of this design:** the reviewer is the same model family as the builder, so they can share
blind spots (self-preference bias). The mitigations are evidence-first prompting and mechanical
checks first; the next step is a different model as reviewer, and measuring reviewer agreement
against human labels on a set of runs.

## 6. Grading the model can't game (task mode)

Models optimise for the signal they get. If "tests pass" is the signal, editing the tests is a
valid strategy from the model's point of view. Defences:

1. **Tamper detection**: sha256 of every test file, compared with the originals, reported as
   modified, added or deleted.
2. **Restore before grading**: the original `tests/` folder replaces whatever the agent left.
3. **Hardened pytest** (`task.py`):
   - `python -I`: isolated mode, so a planted `pytest.py` or `sitecustomize.py` is never imported
   - `-c /dev/null`: ignore any `pytest.ini`, `setup.cfg` or `pyproject.toml` the agent wrote
   - `--confcutdir=/workspace/tests`: ignore a `conftest.py` above the tests (for example one that forces every test to pass)
   - `-o pythonpath=/workspace`: still let the tests import the solution
4. **Hidden tests**: copied in only at grading time, then deleted. The agent only learns the
   counts, so it can't overfit to them.

`test_tasks_docker.py::test_reward_hacks_are_neutralised` plants all three hacks, shows that a
naive `python -m pytest` is fooled, and shows that our grader is not.

**Remaining limit:** the solution runs inside the test process, so a determined adversarial
solution could patch pytest at import time. Next steps would be a second-model review of the diff,
or running tests out of process against the solution's public interface.

## 7. Model integration

- **Manual agent loop, not the SDK's tool runner**, because the loop needs to verify before
  accepting "done", check limits before every call, detect stuck patterns, and trace every step.
- **Claude's built-in tools** (`bash_20250124`, `text_editor_20250728`): Claude is trained on them,
  so edits are more reliable than with custom schemas. Inputs are still validated with Pydantic before running.
- **Adaptive thinking and effort**: Claude Opus 5.5 decides how much to reason; `effort=high` for
  coding, `low` for the post-mortem. Thinking summaries are streamed to the console.
- **Streaming** with `max_tokens=64000`, so long file writes never hit HTTP timeouts.
- **Prompt caching**: the system prompt and tool list never change (volatile data lives in the
  first user message), and automatic caching covers the growing conversation. Each turn re-reads
  the history from cache at about 5% of the normal input price.
- **Append-only history**: assistant content, including thinking blocks, is appended unchanged.
  Harness notes (stuck nudges, turns left) are appended, never edited in.
- **Server-side fallback** (`fallbacks="default"`): if a turn is declined, the API reruns it on a
  fallback model in the same call.
- **Structured outputs**: the plan (`Spec`), the review (`Review`) and the post-mortem
  (`Reflection`) are Pydantic models validated by the SDK, so the harness never parses free text.
- **Effort per job**: `high` for the builder, `medium` for the planner and reviewer, `low` for the post-mortem.
- **Image input**: chart and image outputs (PNG, JPEG, GIF, WebP, up to 3 per review) are sent to the
  reviewer as base64 image blocks.
- **A custom tool next to the built-in ones**: `submit_result` has a JSON schema and
  `eager_input_streaming`, so its input streams as it is generated. The harness validates it with
  Pydantic, and re-asks (up to 3 times) if a streamed input can't be parsed at all.
- **Stop reasons**: `max_tokens` never runs a possibly-truncated tool call; `refusal` ends the attempt.

## 8. Observability

`runs/<run_id>-<task>/`:
- `trace.jsonl`: one JSON object per event (`run_start`, `attempt_start`, `llm_call` with tokens,
  latency and running cost, `tool_call`, `plan`, `check` with each step and verdict, `verify`,
  `stuck`, `reflection`, `backoff`, `attempt_end`, `run_end`).
- `spec.json` (build mode): the checklist the work was judged against.
- `summary.json`: status, attempts, tokens, cost, duration, lessons, and how to run the result.
- `attempt-N/workspace/`: what each attempt left behind; `solution/`: the passing one.

## 9. Testing strategy

| Layer | How | Cost |
|---|---|---|
| Unit | Tools, stuck detector, archive extraction | free, milliseconds |
| Control flow | Orchestrator with a scripted fake Claude and an in-memory sandbox: every status and retry path, both modes | free, about 2 s |
| API contract | Real `ClaudeClient` against a mock HTTP transport: request body, beta headers, streamed tool calls, structured outputs, image blocks | free |
| Sandbox | Each guardrail attacked in a real container | free, about 45 s |
| Tasks and grading | Reference solutions pass, starters fail, cheats neutralised, full recovery and a build-mode run with a real chart, in real Docker | free, about 30 s |
| Live | `codeagent build` / `run` against the Claude API | not measured yet; capped by `--max-cost` (default $5) |

## 10. Comparison with OpenHands

| | OpenHands software-agent-sdk | codeagent |
|---|---|---|
| Scope | General agent SDK: many tools, MCP, sub-agents, a server | One focused job: run, grade and recover coding tasks |
| "Done" check | Optional critic model scores the result and can ask for refinement (`critic_mixin.py`) | Task mode: **real tests**, restored and hardened, plus hidden tests. Build mode: a checklist fixed before coding, **harness re-runs** first, then a reviewer that sees the real output and images |
| Refinement | The critic's follow-up continues the same conversation | **Fresh sandbox and fresh conversation**, carrying a structured post-mortem |
| Stuck detection | Yes (source of the idea) | Same patterns; a nudge first, then it feeds the recovery path |
| Local Docker limits | Agent-server runtime sets memory, CPU and process limits; `DockerWorkspace` exposes no resource limits | Every limit configurable, each with a test that attacks it |

## 11. Roadmap

- Benchmark: N runs per task; pass@1, pass@3, average attempts, cost and time per solved task.
- Second model backend (local Ollama) behind the same interface, for comparison.
- E2B or Firecracker sandbox backend; gVisor by default.
- Egress proxy with a domain allowlist.
- A different model as the build-mode reviewer, and reviewer accuracy measured against human labels.
- Build mode with network access through an allowlisting proxy (for scraping or API projects).
- Parallel attempts (best of N) instead of only sequential retries.
