"""Stuck detection: notice when the agent is going round in circles.

The idea comes from OpenHands' StuckDetector (MIT licence), whose default thresholds are
4 identical action/result pairs, 3 identical failing actions and a 6-step alternation.
This is our own, smaller implementation over tool calls.

What we do about it differs from OpenHands: the first time, the agent gets a nudge to change
approach; the second time, the attempt ends and the recovery path starts a fresh one.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    action: str        # canonical tool call (name + sorted JSON input)
    observation: str   # hash of what the tool returned
    failed: bool


class StuckDetector:
    def __init__(self, repeat: int = 4, repeat_failure: int = 3, alternating: int = 6):
        self.repeat = repeat
        self.repeat_failure = repeat_failure
        self.alternating = alternating
        self.steps: list[Step] = []

    def record(self, action: str, observation: str, failed: bool) -> None:
        digest = hashlib.sha256(observation.encode()).hexdigest()[:16]
        self.steps.append(Step(action, digest, failed))

    def reset(self) -> None:
        """Start a new detection window, e.g. after nudging the agent."""
        self.steps.clear()

    def check(self) -> str | None:
        """Return a description of the loop if the agent looks stuck, else None."""
        s = self.steps
        if len(s) >= self.repeat:
            window = s[-self.repeat:]
            if all(st.action == window[-1].action and st.observation == window[-1].observation for st in window):
                return f"ran the same tool call {self.repeat} times in a row and got the same result each time"
        if len(s) >= self.repeat_failure:
            window = s[-self.repeat_failure:]
            if all(st.failed and st.action == window[-1].action for st in window):
                return f"ran the same failing tool call {self.repeat_failure} times in a row"
        if len(s) >= self.alternating:
            window = s[-self.alternating:]
            a, b = window[0], window[1]
            if a.action != b.action and all(
                (st.action, st.observation) == ((a, b)[i % 2].action, (a, b)[i % 2].observation)
                for i, st in enumerate(window)
            ):
                return f"alternated between the same two tool calls for {self.alternating} steps without progress"
        return None
