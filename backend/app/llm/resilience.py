"""Resilience primitives: fault injection switches and per-dependency circuit breakers.

Fault switches exist for the live demo only (settings.demo_mode). They can be set with
the FAULTS env var (comma-separated) or the admin endpoint:
  primary_model_down  - every primary model call fails (backup models still work)
  all_models_down     - every model call fails
  embedding_down      - embedding calls fail (retrieval falls back to full-text)
  sql_error           - billing queries fail (overview card fallback)
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field

FAULT_NAMES = ("primary_model_down", "all_models_down", "embedding_down", "sql_error")
_faults: dict[str, bool] = {k: False for k in FAULT_NAMES}
for _name in filter(None, os.environ.get("FAULTS", "").split(",")):
    if _name.strip() in _faults:
        _faults[_name.strip()] = True


class InjectedFault(RuntimeError):
    pass


def faults() -> dict[str, bool]:
    return dict(_faults)


def set_faults(**values: bool) -> dict[str, bool]:
    for k, v in values.items():
        if k in _faults:
            _faults[k] = bool(v)
    return faults()


def check(name: str) -> None:
    if _faults.get(name):
        raise InjectedFault(f"injected fault: {name}")


@dataclass
class CircuitBreaker:
    """Opens for `open_s` when the error rate over the last `window_s` exceeds `threshold`
    (with at least `min_calls` calls). After that it is half-open: one trial call is let
    through; success closes the breaker, failure opens it for another `open_s`."""

    name: str
    window_s: float = 30.0
    threshold: float = 0.5
    min_calls: int = 4
    open_s: float = 30.0
    calls: deque = field(default_factory=deque)  # (time, ok)
    opened_at: float | None = None
    trial_at: float | None = None  # half-open trial in flight since

    def _trim(self, now: float) -> None:
        while self.calls and now - self.calls[0][0] > self.window_s:
            self.calls.popleft()

    def allow(self) -> bool:
        if self.opened_at is None:
            return True
        now = time.monotonic()
        if now - self.opened_at < self.open_s:
            return False
        # Half-open: one trial at a time. A trial that never reports back (cancelled)
        # stops blocking after open_s.
        if self.trial_at is not None and now - self.trial_at < self.open_s:
            return False
        self.trial_at = now
        return True

    def record(self, ok: bool) -> None:
        now = time.monotonic()
        if self.opened_at is not None:
            if now - self.opened_at < self.open_s:
                return  # a call that started before the breaker opened
            self.trial_at = None
            if ok:  # trial succeeded: close with a clean window
                self.opened_at = None
                self.calls.clear()
            else:  # trial failed: open again
                self.opened_at = now
            return
        self.calls.append((now, ok))
        self._trim(now)
        fails = sum(1 for _, o in self.calls if not o)
        if len(self.calls) >= self.min_calls and fails / len(self.calls) > self.threshold:
            self.opened_at = now

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "open" if time.monotonic() - self.opened_at < self.open_s else "half-open"


_breakers: dict[str, CircuitBreaker] = {}


def breaker(name: str) -> CircuitBreaker:
    if name not in _breakers:
        _breakers[name] = CircuitBreaker(name)
    return _breakers[name]


def breaker_states() -> dict[str, str]:
    return {k: b.state for k, b in _breakers.items()}


def reset() -> None:
    _breakers.clear()
    set_faults(**{k: False for k in FAULT_NAMES})
