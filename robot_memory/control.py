"""Supervise one bounded skill segment in a serialized decision loop.

All times are seconds on the same monotonic clock as working memory. A segment
starts with a fixed deadline; ticks never extend it. The driver must enforce
the same motion budget, including its own reaction and stopping margin, even
if no further ticks arrive. This module has no background timer.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Protocol

from .evidence import Requirement, WorkingMemory


@dataclass(frozen=True)
class Segment:
    """One action up to a safe checkpoint, with a skill-specific safe exit."""

    name: str
    requirements: tuple[Requirement, ...]
    horizon: float
    exit_action: str

    def __post_init__(self) -> None:
        for label in (self.name, self.exit_action):
            if not isinstance(label, str) or not label.strip():
                raise ValueError("segment name and exit_action must be nonempty strings")
        if type(self.horizon) not in (float, int) or not isfinite(self.horizon) or self.horizon <= 0:
            raise ValueError("horizon must be finite and positive")
        if not isinstance(self.requirements, tuple) or not all(
            isinstance(requirement, Requirement) for requirement in self.requirements
        ):
            raise ValueError("requirements must be a tuple of Requirement objects")


class Driver(Protocol):
    """Calls return after acknowledgement and must never re-enter the supervisor."""

    def start(self, subject: str, segment: Segment) -> None: ...

    def stop(self, subject: str, segment: Segment, exit_action: str) -> None: ...


@dataclass(frozen=True)
class Decision:
    status: str
    reason: str
    # Conditions requiring attention, in skill declaration order.
    missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Run:
    subject: str
    segment: Segment
    deadline: float
    targets: tuple[tuple[Requirement, float], ...]


class Supervisor:
    """All input, including evidence updates, is serialized by the caller.

    finish() is called only after positive driver feedback that the current
    segment has reached its checkpoint. The caller is responsible for matching
    that acknowledgement to the active command and checking task success.
    """

    def __init__(self, wm: WorkingMemory, driver: Driver) -> None:
        self._memory = wm
        self._driver = driver
        self._last_time: float | None = None
        self._run: _Run | None = None
        self._fault: str | None = None

    @property
    def active(self) -> Segment | None:
        """Retains the segment when a safe exit could not be confirmed."""
        return self._run.segment if self._run is not None else None

    @property
    def faulted(self) -> bool:
        return self._fault is not None

    def _check_clock(self, now: float) -> None:
        if (type(now) not in (int, float) or not isfinite(now)
                or (self._last_time is not None and now < self._last_time)):
            if self._run is not None and not self.faulted:
                self._exit("invalid or decreasing decision timestamp", latch=True)
            raise ValueError("decision time must be finite and nondecreasing")
        self._last_time = now

    def _assess(self, subject: str, segment: Segment, now: float,
                horizon: float) -> tuple[dict[str, str], tuple[tuple[Requirement, float], ...]]:
        targets = []
        missing = {}
        for requirement in segment.requirements:
            assessment = self._memory.assess(subject, requirement, now, horizon)
            if assessment.state != "supported":
                missing[requirement.key] = f"{requirement.key}: {assessment.state} ({assessment.reason})"
            elif requirement.max_drift is not None:
                targets.append((requirement, assessment.target()))
        return missing, tuple(targets)

    def _drift_objection(self, run: _Run, now: float) -> str | None:
        for requirement, target in run.targets:
            # A reading can contradict the commanded position now even if it
            # would expire before the next checkpoint.
            current = self._memory.assess(run.subject, requirement, now)
            if current.state != "supported":
                return f"{requirement.key}: {current.state} ({current.reason})"
            for sample in current.evidence:
                if sample.estimate is None or abs(sample.estimate - target) > requirement.max_drift:
                    return f"{requirement.key}: observation is outside the dispatched target tolerance"
        return None

    def _exit(self, reason: str, *, latch: bool = False) -> Decision:
        run = self._run
        assert run is not None
        try:
            self._driver.stop(run.subject, run.segment, run.segment.exit_action)
        except Exception as error:
            self._fault = f"{reason}; exit unconfirmed: {error}"
            return Decision("fault", self._fault)
        self._run = None
        if latch:
            self._fault = reason
            return Decision("fault", reason)
        return Decision("stopped", reason)

    def begin(self, subject: str, segment: Segment, now: float) -> Decision:
        self._check_clock(now)
        if self._fault is not None:
            return Decision("fault", self._fault)
        if self._run is not None:
            # A duplicate/new request cannot start another motion or postpone
            # expiry of the one currently in flight.
            decision = self._inspect(now, checkpoint=False)
            if decision.status != "running":
                return decision
            return Decision("busy", f"{self._run.segment.name} is already running")
        if not isinstance(subject, str) or not subject.strip():
            raise ValueError("subject must be a nonempty string")
        if not isinstance(segment, Segment):
            raise ValueError("segment must be a Segment")
        deadline = now + segment.horizon
        if not isfinite(deadline) or deadline <= now:
            raise ValueError("segment deadline cannot be represented on this clock")
        missing, targets = self._assess(subject, segment, now, segment.horizon)
        if missing:
            return Decision("blocked", "; ".join(missing.values()), tuple(missing))
        self._run = _Run(subject, segment, deadline, targets)
        try:
            self._driver.start(subject, segment)
        except Exception as error:
            # A failed acknowledgement may still have started physical motion.
            return self._exit(f"start unconfirmed: {error}", latch=True)
        return Decision("running", f"started {segment.name}")

    def tick(self, now: float) -> Decision:
        """Process a clock or evidence event, checking to the original deadline."""
        self._check_clock(now)
        return self._inspect(now, checkpoint=False)

    def interrupt(self, reason: str, now: float) -> Decision:
        """Request the skill's safe exit, retaining any existing driver fault."""
        self._check_clock(now)
        if self._fault is not None:
            return Decision("fault", self._fault)
        if self._run is None:
            return Decision("idle", "no active segment")
        return self._exit(reason)

    def finish(self, now: float) -> Decision:
        """Accept an externally confirmed checkpoint at or before the deadline."""
        self._check_clock(now)
        return self._inspect(now, checkpoint=True)

    def _inspect(self, now: float, checkpoint: bool) -> Decision:
        if self._fault is not None:
            return Decision("fault", self._fault)
        run = self._run
        if run is None:
            return Decision("idle", "no active segment")
        if now > run.deadline or (now == run.deadline and not checkpoint):
            return self._exit(f"deadline reached without timely checkpoint for {run.segment.name}")
        remaining = 0.0 if checkpoint else run.deadline - now
        try:
            missing, _ = self._assess(run.subject, run.segment, now, remaining)
            objection = "; ".join(missing.values()) if missing else self._drift_objection(run, now)
        except Exception as error:
            return self._exit(f"could not assess ongoing segment: {error}", latch=True)
        if objection is not None:
            return self._exit(objection)
        if checkpoint:
            self._run = None
            return Decision("finished", f"checkpoint acknowledged for {run.segment.name}")
        return Decision("running", f"conditions support {run.segment.name}")
