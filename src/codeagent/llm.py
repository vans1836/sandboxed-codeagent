"""Claude API access: one streamed agent turn, one structured post-mortem, and cost accounting."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import anthropic
from pydantic import BaseModel, Field

from .config import ModelConfig

# USD per million tokens: (input, output, cache write with 5-minute TTL, cache read).
# Estimates for budgeting only: check https://claude.com/pricing for current rates.
PRICING: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
    "claude-fable-5-2": (8.00, 40.00, 10.00, 0.20),
}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0

    @classmethod
    def from_api(cls, usage: Any) -> "Usage":
        if usage is None:
            return cls()
        return cls(
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        )

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.cache_read_tokens += other.cache_read_tokens

    def cost_usd(self, model: str) -> float:
        rates = PRICING.get(model)
        if rates is None:
            return 0.0
        i, o, cw, cr = rates
        return (
            self.input_tokens * i
            + self.output_tokens * o
            + self.cache_write_tokens * cw
            + self.cache_read_tokens * cr
        ) / 1_000_000

    def to_dict(self) -> dict:
        return asdict(self)


class Reflection(BaseModel):
    """The post-mortem written after a failed attempt. Returned as validated JSON (structured outputs)."""

    root_cause: str = Field(description="Why the attempt failed, in one or two sentences.")
    strategy: str = Field(description="What the next attempt should do differently. Concrete and actionable.")
    avoid: list[str] = Field(description="Specific mistakes or dead ends the next attempt must not repeat.")


class MalformedResponseError(Exception):
    """A streamed tool input could not be parsed, even after re-asking."""


class ClaudeClient:
    """Thin wrapper so the agent loop can be tested with a fake that has the same methods:
    agent_turn (the loop), reflect (post-mortem), plan and review (build mode)."""

    def __init__(self, cfg: ModelConfig, client: anthropic.Anthropic | None = None):
        self.cfg = cfg
        # The SDK retries rate limits, 5xx and connection errors with exponential backoff.
        self.client = client or anthropic.Anthropic(max_retries=cfg.api_max_retries)

    def _options(self, effort: str, with_task_budget: bool) -> dict:
        betas: list[str] = []
        opts: dict[str, Any] = {}
        output_config: dict[str, Any] = {"effort": effort}
        if self.cfg.use_fallbacks:
            # If a turn is declined by a safety classifier, the API reruns it on a fallback model.
            betas.append("server-side-fallback-2026-07-01")
            opts["fallbacks"] = "default"
        if with_task_budget and self.cfg.task_budget_tokens:
            # Tells the model how many tokens it has, so it paces itself instead of being cut off.
            betas.append("task-budgets-2026-03-13")
            output_config["task_budget"] = {"type": "tokens", "total": self.cfg.task_budget_tokens}
        opts["output_config"] = output_config
        if betas:
            opts["betas"] = betas
        return opts

    def agent_turn(
        self,
        *,
        system: str,
        messages: list,
        tools: list,
        on_event: Callable[[Any], None] | None = None,
    ):
        """One model call, streamed so long outputs never hit HTTP timeouts. Returns the full message."""
        last_error: ValueError | None = None
        for _ in range(3):
            try:
                with self.client.beta.messages.stream(
                    model=self.cfg.model,
                    max_tokens=self.cfg.max_tokens,
                    system=system,
                    messages=messages,
                    tools=tools,
                    thinking={"type": "adaptive", "display": "summarized"},  # the model decides how much to think
                    cache_control={"type": "ephemeral"},  # automatic prompt caching of the growing conversation
                    **self._options(self.cfg.effort, with_task_budget=True),
                ) as stream:
                    if on_event is not None:
                        for event in stream:
                            on_event(event)
                    return stream.get_final_message()
            except ValueError as e:
                # With eager input streaming the SDK raises ValueError for tool-input JSON it cannot
                # parse. API errors are not ValueErrors, so they still propagate. Re-ask, a few times.
                last_error = e
        raise MalformedResponseError(f"unparseable streamed tool input: {last_error}")

    def _parse(self, content: Any, schema: type[BaseModel], effort: str):
        resp = self.client.beta.messages.parse(
            model=self.cfg.model,
            max_tokens=16_000,
            messages=[{"role": "user", "content": content}],
            output_format=schema,
            **self._options(effort, with_task_budget=False),
        )
        if resp.stop_reason == "refusal":
            return None, resp.usage
        return resp.parsed_output, resp.usage

    def plan(self, prompt: str):
        """Build mode: turn a request into a fixed acceptance checklist (build_mode.Spec)."""
        from .build_mode import Spec
        return self._parse(prompt, Spec, self.cfg.planning_effort)

    def review(self, content: list):
        """Build mode: grade a submission (build_mode.Review). `content` may include images."""
        from .build_mode import Review
        return self._parse(content, Review, self.cfg.review_effort)

    def reflect(self, prompt: str) -> tuple[Reflection | None, Any]:
        """Post-mortem of a failed attempt, as a validated Pydantic object."""
        return self._parse(prompt, Reflection, self.cfg.reflection_effort)
