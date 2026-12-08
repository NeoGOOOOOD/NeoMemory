"""Live working memory for positive Boolean action prerequisites.

Use one trusted clock and serialize calls in the controller event loop. Source
names identify physical origins, and sample IDs are globally unique raw-sample
identifiers. Forwarders must preserve the capture time and both identifiers.
Distinct channels with a common failure mode must share a source name.

This is a live view, not a historical query store. Per source it keeps the
latest capture. Tied positive readings retain numeric extrema and a missing
estimate; a tied negative remains a veto. Older captures cannot supersede it. A future receipt is never evidence
at an earlier decision time. Historical replay uses a new instance and feeds
events in receipt order. Invalidation watermarks survive after samples expire.
Memory is bounded by the configured condition and source capacities. Overflow
raises instead of silently evicting provenance or an invalidation watermark.
Source identities persist across invalidations. A shared retained sample
merges two source names for corroboration on that condition. The memory cannot
authenticate a sensor, or detect every relabeled sample after supersession.
"""

from dataclasses import dataclass, field
from math import isfinite


def _identifier(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _finite(value: float, name: str) -> None:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{name} must be finite")


def _positive_int(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class Observation:
    subject: str
    key: str
    value: bool
    captured_at: float
    received_at: float
    source: str
    sample_id: str
    estimate: float | None = None

    def __post_init__(self) -> None:
        for name in ("subject", "key", "source", "sample_id"):
            _identifier(getattr(self, name), name)
        if type(self.value) is not bool:
            raise ValueError("value must be a Boolean")
        _finite(self.captured_at, "captured_at")
        _finite(self.received_at, "received_at")
        if self.estimate is not None:
            _finite(self.estimate, "estimate")
        if self.received_at < self.captured_at:
            raise ValueError("received_at must be at or after captured_at")


@dataclass(frozen=True)
class Requirement:
    key: str
    max_age: float
    min_sources: int = 1
    max_drift: float | None = None

    def __post_init__(self) -> None:
        _identifier(self.key, "key")
        _finite(self.max_age, "max_age")
        if self.max_age < 0:
            raise ValueError("max_age must be nonnegative")
        _positive_int(self.min_sources, "min_sources")
        if self.max_drift is not None:
            _finite(self.max_drift, "max_drift")
            if self.max_drift < 0:
                raise ValueError("max_drift must be nonnegative")


@dataclass(frozen=True)
class Assessment:
    state: str
    evidence: tuple[Observation, ...]
    reason: str

    def target_sample(self) -> Observation:
        """Select the same supporting acquisition for dispatch and learning."""
        if self.state != "supported":
            raise ValueError("A target needs supported evidence")
        latest = max(self.evidence, key=lambda obs: (obs.captured_at, obs.source, obs.sample_id))
        if latest.estimate is None:
            raise ValueError("A target needs a numeric estimate")
        return latest

    def target(self) -> float:
        sample = self.target_sample()
        assert sample.estimate is not None
        return sample.estimate


@dataclass
class _Condition:
    cutoff: float = float("-inf")
    overflow_at: float = float("-inf")
    collision_at: float = float("-inf")
    by_source: dict[str, tuple[Observation, ...]] = field(default_factory=dict)
    groups: dict[str, str] = field(default_factory=dict)


class WorkingMemory:
    def __init__(self, max_conditions: int = 4096,
                 max_sources_per_condition: int = 64) -> None:
        _positive_int(max_conditions, "max_conditions")
        _positive_int(max_sources_per_condition, "max_sources_per_condition")
        self._max_conditions = max_conditions
        self._max_sources = max_sources_per_condition
        self._conditions: dict[tuple[str, str], _Condition] = {}

    def _condition(self, subject: str, key: str) -> _Condition:
        pair = (subject, key)
        if pair not in self._conditions:
            if len(self._conditions) >= self._max_conditions:
                raise OverflowError("condition capacity exceeded")
            self._conditions[pair] = _Condition()
        return self._conditions[pair]

    def observe(self, obs: Observation) -> None:
        condition = self._condition(obs.subject, obs.key)
        if obs.captured_at <= condition.cutoff:
            return
        current = condition.by_source.get(obs.source, ())
        if not current and len(condition.by_source) >= self._max_sources:
            condition.overflow_at = max(obs.captured_at, condition.overflow_at)
            raise OverflowError("source capacity exceeded; condition requires revalidation")
        same_sample = [item for records in condition.by_source.values() for item in records
                       if item.sample_id == obs.sample_id]
        if any(item.captured_at != obs.captured_at for item in same_sample):
            condition.collision_at = max(condition.collision_at, obs.captured_at,
                                         *(item.captured_at for item in same_sample))
            raise ValueError("a retained raw sample ID has conflicting capture times")
        if obs.estimate is not None and any(
            item.estimate is not None and item.estimate != obs.estimate for item in same_sample
        ):
            condition.collision_at = max(condition.collision_at, obs.captured_at)
            raise ValueError("a retained raw sample has conflicting estimates")
        condition.groups.setdefault(obs.source, obs.source)
        if same_sample:
            # Shared raw data prove these origins cannot corroborate each other,
            # even when their next samples carry different IDs.
            shared = {condition.groups[item.source] for item in same_sample}
            shared.add(condition.groups[obs.source])
            if len(shared) > 1:
                representative = min(shared)
                for source, group in condition.groups.items():
                    if group in shared:
                        condition.groups[source] = representative
        if current and obs.captured_at < current[0].captured_at:
            return
        if not current or obs.captured_at > current[0].captured_at:
            condition.by_source[obs.source] = (obs,)
            return
        # Retain the full numeric spread without growing a buffer of tied frames.
        # Sorting first gives identical values one deterministic, earliest receipt.
        tied = sorted((*current, obs), key=lambda item: (item.received_at, item.sample_id))
        negative = next((item for item in tied if not item.value), None)
        missing = next((item for item in tied if item.value and item.estimate is None), None)
        numeric = [item for item in tied if item.value and item.estimate is not None]
        keep = [item for item in (negative, missing) if item is not None]
        if numeric:
            low = min(numeric, key=lambda item: item.estimate)
            high = max(numeric, key=lambda item: item.estimate)
            keep.append(low)
            if low != high:
                keep.append(high)
        condition.by_source[obs.source] = tuple(keep)

    def invalidate(self, subject: str, key: str, at: float) -> None:
        _identifier(subject, "subject")
        _identifier(key, "key")
        _finite(at, "at")
        condition = self._condition(subject, key)
        if at <= condition.cutoff:
            return
        condition.cutoff = at

    def assess(self, subject: str, requirement: Requirement, now: float,
               horizon: float = 0.0, *, captured_after: float | None = None) -> Assessment:
        """A live decision uses only evidence already received by now."""
        return self.assess_recorded(subject, requirement, now, received_by=now,
                                    horizon=horizon, captured_after=captured_after)

    def assess_recorded(self, subject: str, requirement: Requirement, now: float, *,
                        received_by: float, horizon: float = 0.0,
                        captured_after: float | None = None) -> Assessment:
        """Assess evidence aged at now, using receipts available by the stated cutoff.

        For retrospective decisions feed capture groups through now into a fresh memory.
        """
        _identifier(subject, "subject")
        _finite(now, "now")
        _finite(received_by, "received_by")
        _finite(horizon, "horizon")
        if captured_after is not None:
            _finite(captured_after, "captured_after")
        if horizon < 0:
            raise ValueError("horizon must be nonnegative")
        condition = self._conditions.get((subject, requirement.key))
        if condition is None:
            return Assessment("unknown", (), "no observations for this condition")
        if condition.overflow_at > condition.cutoff:
            return Assessment("unknown", (), "an observation exceeded source capacity")
        if condition.collision_at > condition.cutoff:
            return Assessment("unknown", (), "a raw sample ID has inconsistent metadata or estimates")
        active = [records for records in condition.by_source.values()
                  if records[0].captured_at > condition.cutoff]
        fresh = tuple(sorted(
            (obs for records in active for obs in records
             if obs.received_at <= received_by and 0 <= now - obs.captured_at <= requirement.max_age),
            key=lambda obs: (obs.source, obs.sample_id, obs.value),
        ))
        if not fresh:
            return Assessment("unknown", (), "no current evidence after invalidation and age checks")
        if any(not obs.value for obs in fresh):
            if any(obs.value for obs in fresh):
                return Assessment("conflict", fresh, "current observations disagree")
            return Assessment("refuted", fresh, "a current observation contradicts the condition")
        # A query earlier than a channel's latest receipt cannot reconstruct
        # the displaced report, which might have been a current negative.
        if any(all(obs.received_at > received_by or obs.captured_at > now for obs in records) for records in active):
            return Assessment("unknown", fresh, "decision predates retained evidence from a source")
        if requirement.max_drift is not None:
            if any(obs.estimate is None for obs in fresh):
                return Assessment("unknown", fresh, "missing a numeric target estimate")
            estimates = [obs.estimate for obs in fresh]
            if max(estimates) - min(estimates) > requirement.max_drift:
                return Assessment("conflict", fresh, "current numeric estimates disagree beyond tolerance")
        # Only affirmative evidence covering the whole segment can authorize it.
        # A negative valid at the start already vetoed the segment above.
        covering = tuple(obs for obs in fresh
                         if (captured_after is None or obs.captured_at > captured_after)
                         and now - obs.captured_at + horizon <= requirement.max_age)
        if len({condition.groups[obs.source] for obs in covering}) < requirement.min_sources:
            return Assessment("unknown", fresh, "insufficient independent evidence within the required time window")
        return Assessment("supported", covering, "independent evidence covers the action horizon")
