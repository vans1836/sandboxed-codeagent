"""All limits in one place. Every guardrail the system enforces is a field here."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SandboxLimits:
    """Per-container limits, enforced by Docker and by the in-container helper."""

    cpus: float = 1.0
    memory: str = "512m"            # hard RAM cap; swap is disabled
    pids: int = 128                 # caps fork bombs
    workspace_size: str = "128m"    # /workspace is a size-capped tmpfs (a disk quota)
    tmp_size: str = "64m"
    network: str = "none"           # "none" = no network at all; "bridge" = normal egress
    command_timeout_s: float = 30.0  # wall-clock limit for one bash command
    max_output_bytes: int = 16_000   # per stream; head and tail are kept
    runtime: str | None = None       # e.g. "runsc" to run under gVisor


@dataclass(frozen=True)
class AgentLimits:
    """Limits on the agent loop and the recovery loop."""

    max_attempts: int = 3                 # fresh-sandbox retries (the recovery path)
    max_steps_per_attempt: int = 30       # model calls per attempt
    max_verify_rounds_per_attempt: int = 3  # "I'm done" -> tests fail -> feedback, per attempt
    attempt_timeout_s: float = 900.0
    run_timeout_s: float = 2700.0
    verify_timeout_s: float = 120.0
    max_cost_usd: float = 5.0             # hard spend cap across the whole run


@dataclass(frozen=True)
class ModelConfig:
    model: str = "claude-opus-5-5"
    effort: str = "high"             # low | medium | high | xhigh | max
    reflection_effort: str = "low"
    planning_effort: str = "medium"  # build mode: prompt -> acceptance checklist
    review_effort: str = "medium"    # build mode: grading a submission
    max_tokens: int = 64_000
    use_fallbacks: bool = True       # server-side fallback model if a turn is declined
    task_budget_tokens: int | None = None  # beta: tells the model its token budget
    api_max_retries: int = 4         # SDK retries 429/5xx/connection errors with backoff


@dataclass(frozen=True)
class RunConfig:
    sandbox: SandboxLimits = field(default_factory=SandboxLimits)
    agent: AgentLimits = field(default_factory=AgentLimits)
    model: ModelConfig = field(default_factory=ModelConfig)
    runs_dir: str = "runs"
