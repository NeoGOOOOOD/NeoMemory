"""Pair measured values around an event to test a constant-value prediction.

Use one recorder per scene/session. Inputs to measure() are already adjudicated
numeric samples. Session resolves conflicting raw reports before calling it.
Deliver events and measurements in capture
order on one monotonic clock, or buffer until upstream event watermarks permit
it. Late messages cannot retroactively correct a previously committed episode.
Sample IDs must come from independent acquisitions, including across replays.
The recorder rejects duplicate IDs per key and retains these IDs for the session.
The resulting residual describes a temporal association, not an event's cause.
"""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite

from .learning import Episode, ExperienceStore


DEFAULT_PAIR_MAX_AGE = 5.0


@dataclass(frozen=True)
class _Sample:
    value: float
    id: str
    at: float


@dataclass(frozen=True)
class _Interval:
    event: str
    at: float
    tolerance: float
    before: _Sample


def _label(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip())


class Recorder:
    def __init__(self, store: ExperienceStore, scene: str, split: str, skill: str,
                 context: str, *, rule_scope: str = "", max_age: float = DEFAULT_PAIR_MAX_AGE,
                 execution_lookup: Callable[[str, str, float, float], tuple[bool, str]] | None = None):
        if not all(_label(value) for value in (scene, skill, context)):
            raise ValueError("scene, skill and context must be nonempty strings")
        if split not in ("train", "holdout"):
            raise ValueError("split must be train or holdout")
        if not isfinite(max_age) or max_age <= 0:
            raise ValueError("max_age must be finite and positive")
        self._store = store
        self._scene = scene
        self._split = split
        self._skill = skill
        self._context = context
        self._rule_scope = rule_scope
        self._max_age = max_age
        self._execution_lookup = execution_lookup
        self._latest: dict[str, _Sample] = {}
        self._pending: dict[str, _Interval] = {}
        self._watermark: dict[str, float] = {}
        self._seen: set[tuple[str, str]] = set()

    def event(self, event: str, at: float, key: str, tolerance: float) -> bool:
        """Open an interval only with a recent sample strictly before this event."""
        if not _label(event) or not _label(key):
            raise ValueError("event and key must be nonempty strings")
        if not isfinite(at) or not isfinite(tolerance) or tolerance < 0:
            raise ValueError("event time and nonnegative tolerance must be finite")
        self._watermark[key] = max(at, self._watermark.get(key, at))
        # Consume the baseline even on ambiguity. Another event cannot reuse it.
        before = self._latest.pop(key, None)
        if self._pending.pop(key, None) is not None:
            return False
        if before is None or not 0 < at - before.at <= self._max_age:
            return False
        self._pending[key] = _Interval(event, at, tolerance, before)
        return True

    def invalidate(self, key: str, at: float) -> None:
        """An independent change makes measurements spanning it unsuitable for learning."""
        self._pending.pop(key, None)
        self._latest.pop(key, None)
        self._watermark[key] = max(at, self._watermark.get(key, at))

    def measure(self, key: str, value: float, sample_id: str,
                captured_at: float) -> Episode | None:
        """Return a persisted episode, or None if this reading makes no pair."""
        if not _label(key) or not _label(sample_id):
            raise ValueError("key and sample ID must be nonempty strings")
        if not isfinite(value) or not isfinite(captured_at):
            raise ValueError("measurement value and capture time must be finite")
        identity = (key, sample_id)
        if identity in self._seen:
            return None
        if captured_at <= self._watermark.get(key, float("-inf")):
            self._seen.add(identity)
            return None

        pending = self._pending.get(key)
        episode = None
        if pending is not None and captured_at - pending.at <= self._max_age:
            identity_fields = (self._scene, self._skill, self._context, pending.event,
                               key, pending.before.id, sample_id)
            if self._rule_scope:
                identity_fields += (self._rule_scope,)
            encoded = json.dumps(identity_fields, separators=(",", ":")).encode()
            executed, outcome = False, "unknown"
            if self._execution_lookup is not None:
                executed, outcome = self._execution_lookup(
                    key, pending.before.id, pending.at, captured_at
                )
            episode = Episode(
                id=sha256(encoded).hexdigest(), scene=self._scene, split=self._split,
                skill=self._skill, context=self._context, event=pending.event, key=key,
                before_error=abs(value - pending.before.value), tolerance=pending.tolerance,
                executed=executed, outcome=outcome, before_sample=pending.before.id,
                after_sample=sample_id, rule_scope=self._rule_scope,
            )
            self._store.record(episode)
        # A storage failure leaves the valid interval available for retry.
        self._seen.add(identity)
        self._pending.pop(key, None)
        self._watermark[key] = captured_at
        self._latest[key] = _Sample(value, sample_id, captured_at)
        return episode
