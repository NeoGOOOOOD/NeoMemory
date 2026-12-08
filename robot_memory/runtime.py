"""Single-task, serialized decision loop. All times are seconds on one clock."""

from dataclasses import dataclass, replace
from itertools import groupby
from math import isfinite
from types import MappingProxyType
from typing import Mapping, Protocol
from uuid import uuid4

from .control import Decision, Segment, Supervisor
from .evidence import Observation, Requirement, WorkingMemory
from .learning import Episode, ExperienceStore
from .recorder import DEFAULT_PAIR_MAX_AGE, Recorder
from .tasks import Probe, Task


@dataclass(frozen=True)
class Command:
    id: str
    subject: str
    segment: Segment
    issued_at: float
    deadline: float
    evidence: tuple[Observation, ...]
    targets: Mapping[str, float]


class RobotDriver(Protocol):
    def start(self, command: Command) -> None: ...

    def stop(self, command: Command, exit_action: str) -> None: ...


class _CommandDriver:
    """Bind acknowledgements to one physical command, including after a retry."""
    def __init__(self, driver: RobotDriver, memory: WorkingMemory):
        self.driver = driver
        self.memory = memory
        self.issued_at = 0.0
        self.command: Command | None = None

    def start(self, subject: str, segment: Segment) -> None:
        checks = [(req, self.memory.assess(subject, req, self.issued_at, segment.horizon))
                  for req in segment.requirements]
        evidence = tuple(obs for _, assessment in checks for obs in assessment.evidence)
        targets = {req.key: assessment.target() for req, assessment in checks if req.max_drift is not None}
        self.command = Command(uuid4().hex, subject, segment, self.issued_at,
                               self.issued_at + segment.horizon, evidence, MappingProxyType(targets))
        self.driver.start(self.command)

    def stop(self, subject: str, segment: Segment, exit_action: str) -> None:
        assert self.command is not None
        self.driver.stop(self.command, exit_action)


@dataclass(frozen=True)
class _Change:
    captured_at: float
    key: str
    probe: Probe | None
    invalidates: bool = True


@dataclass
class _Execution:
    command: Command
    ended_at: float | None = None
    outcome: str = "unknown"


class Session:
    """One bound task attempt. Every callback runs to completion on one event loop.

    advance dispatches at most one command. Observations never start motion.
    After a checkpoint, a new observation of the effects must prove completion
    (capture strictly after dispatch). A stopped or faulted attempt is terminal.
    """
    def __init__(self, task: Task, subject: str, context: str, driver: RobotDriver,
                 store: ExperienceStore | None = None, *, trace_limit: int = 8192,
                 effect_timeout: float | None = None):
        if not subject.strip() or not context.strip():
            raise ValueError("Both a bound subject and a context are required")
        if type(trace_limit) is not int or trace_limit < 1:
            raise ValueError("trace_limit must be a positive integer")
        if effect_timeout is not None and (type(effect_timeout) not in (float, int)
                                            or not isfinite(effect_timeout) or effect_timeout <= 0):
            raise ValueError("effect_timeout must be finite and positive")
        self._effect_timeout = effect_timeout
        self._verify_until = float("inf")
        self.task = task
        self.subject = subject
        self.context = context
        self.memory = WorkingMemory()
        self._driver = _CommandDriver(driver, self.memory)
        self._supervisor = Supervisor(self.memory, self._driver)
        self._index = 0
        self._clock = float("-inf")
        self._started = float("-inf")
        self._state = Decision("ready", "task bound")

        # Snapshot scoped rules at task binding. Disk I/O and new rule versions
        # cannot enter the live control loop halfway through a motion.
        events = {event for event, _ in task.invalidations} | {p.event for p in task.probes}
        self._rule_scope = task.rule_scope
        self._invalidations = {
            event: task.affected(event, store.active_rules(task.skill, context, event, self._rule_scope)
                                 if store else ())
            for event in events
        }
        self._estimate_keys = {probe.key for probe in task.probes}
        upstream_keys = {key for key, _ in task.dependencies}
        self._dependents = {key: task.closure({key}) - {key} for key in upstream_keys}
        self._ranges: dict[str, tuple[float, float, float]] = {}
        self._trace: list[Observation | _Change] = []
        self._trace_limit = trace_limit
        self._trace_truncated = False
        self._sealed = False
        self._executions: list[_Execution] = []

    @property
    def command_id(self) -> str | None:
        command = self._driver.command
        return command.id if command and self._supervisor.active is not None else None

    @property
    def state(self) -> Decision:
        return self._state

    def _recheck_order(self, decision: Decision) -> Decision:
        """Acquire upstream facts first so a new pose cannot discard a fresh reach check."""
        if len(decision.missing) < 2:
            return decision

        def upstream_count(key: str) -> int:
            # Mutually dependent keys are peers. On the acyclic graph between
            # groups, each downstream group has strictly more ancestors.
            downstream = self._dependents.get(key, ())
            return sum(key in self._dependents.get(other, ()) and other not in downstream
                       for other in decision.missing)

        return replace(decision, missing=tuple(sorted(decision.missing, key=upstream_count)))

    def _time(self, now: float) -> None:
        if type(now) not in (int, float) or not isfinite(now) or now < self._clock:
            if self._supervisor.active is not None:
                # The last accepted timestamp still belongs to our clock domain.
                self._fail("invalid session clock", self._clock)
            raise ValueError("decision time must be finite and nondecreasing")
        self._clock = now
        if self._state.status == "verifying" and now > self._verify_until:
            self._state = Decision("stopped", "effect verification timed out", self._state.missing)

    def _fail(self, reason: str, now: float) -> Decision:
        decision = self._supervisor.interrupt(reason, now)
        self._state = decision if decision.status == "fault" else Decision("fault", reason)
        self._close_motion(now, decision)
        return self._state

    def _close_motion(self, now: float, decision: Decision) -> None:
        if not self._executions or self._executions[-1].ended_at is not None:
            return
        execution = self._executions[-1]
        if decision.status == "fault":
            # Unknown duration or execution: do not infer any training labels.
            self._trace_truncated = True
        elif decision.status in ("finished", "stopped"):
            execution.ended_at = now
            if decision.status == "stopped":
                execution.outcome = "interrupted"

    def _monitor(self, now: float) -> Decision:
        if self._state.status == "running":
            self._state = self._supervisor.tick(now)
            self._close_motion(now, self._state)
        return self._state

    def monitor(self, now: float) -> Decision:
        """Periodic clock tick; protection also runs on all live input events."""
        self._time(now)
        return self._monitor(now)

    def _log(self, record: Observation | _Change) -> None:
        if len(self._trace) == self._trace_limit:
            self._trace_truncated = True
        else:
            self._trace.append(record)

    def _check_displacement(self, observation: Observation, now: float) -> None:
        value = observation.estimate
        if value is None or not observation.value:
            return
        for requirement, event in self.task.drift_events:
            if requirement.key != observation.key:
                continue
            # Ignore superseded or invalidated packets. Fresh conflicting
            # positions can still disprove an earlier contact or reach check.
            check = self.memory.assess(self.subject, requirement, now)
            if observation not in check.evidence:
                continue
            stamp = observation.captured_at
            latest, low, high = self._ranges.get(observation.key, (stamp, value, value))
            if stamp < latest:
                continue
            low, high = min(low, value), max(high, value)
            if high - low > requirement.max_drift:
                self._apply_event(event, stamp, confirmed_key=observation.key)
                low = high = value
            self._ranges[observation.key] = stamp, low, high

    def observe(self, observation: Observation, now: float, estimate: float | None = None) -> Decision:
        """The adapter may attach a scalar estimate in the probe's declared units."""
        if self._sealed:
            raise RuntimeError("cannot append observations to a consolidated trace")
        self._time(now)
        if observation.subject != self.subject or observation.received_at > now:
            self._fail("misrouted or not-yet-received observation", now)
            raise ValueError("observation subject/receipt time does not match this session")
        try:
            if estimate is not None:
                if observation.estimate is not None and observation.estimate != estimate:
                    raise ValueError("conflicting numeric estimates for one observation")
                observation = replace(observation, estimate=estimate)
            self.memory.observe(observation)
            if not observation.value:
                # A late refutation cuts off earlier proofs while preserving later acquisitions.
                affected = self._dependents.get(observation.key, ())
                for key in affected:
                    self.memory.invalidate(self.subject, key, observation.captured_at)
                for key in self._estimate_keys.intersection(affected):
                    self._log(_Change(observation.captured_at, key, None))
            self._check_displacement(observation, now)
        except (ValueError, OverflowError) as error:
            return self._fail(str(error), now)
        decision = self._verify(now) if self._state.status == "verifying" else self._monitor(now)
        if observation.key in self._estimate_keys:
            self._log(observation)
        return decision

    def event(self, name: str, at: float, now: float) -> Decision:
        """Invalidate by event occurrence time; delayed delivery cannot erase a later reading."""
        if self._sealed:
            raise RuntimeError("cannot append events to a consolidated trace")
        self._time(now)
        if not name or type(at) not in (float, int) or not isfinite(at) or at > now:
            self._fail("invalid event timestamp or name", now)
            raise ValueError("event needs a name and a finite occurrence time <= now")
        try:
            self._apply_event(name, at)
        except OverflowError as error:
            return self._fail(str(error), now)
        return self._monitor(now)

    def _apply_event(self, name: str, at: float, confirmed_key: str | None = None) -> None:
        for key in self._invalidations.get(name, ()):
            if key != confirmed_key:
                self.memory.invalidate(self.subject, key, at)
        if confirmed_key is not None:
            for key in self._estimate_keys.intersection(self._invalidations.get(name, ())) - {confirmed_key}:
                self._log(_Change(at, key, None))
            return  # Displacement inferred from the new reading supplies no independent event.
        for requirement, event in self.task.drift_events:
            previous = self._ranges.get(requirement.key)
            if event == name and previous is not None and previous[0] <= at:
                del self._ranges[requirement.key]
        probes = {p.key: p for p in self.task.probes if p.event == name}
        affected = self._estimate_keys.intersection(self._invalidations.get(name, ()))
        for key in probes.keys() | affected:
            self._log(_Change(at, key, probes.get(key), key in affected))

    def advance(self, now: float) -> Decision:
        self._time(now)
        if self._state.status == "verifying":
            return self._verify(now)
        if self._state.status not in ("ready", "blocked"):
            return self._monitor(now)
        step = self.task.steps[self._index]
        self._driver.issued_at = now
        self._state = self._recheck_order(self._supervisor.begin(self.subject, step.move, now))
        if self._state.status == "running":
            self._started = now
            assert self._driver.command is not None
            self._executions.append(_Execution(self._driver.command))
        if self._state.status == "fault":
            self._trace_truncated = True
        return self._state

    def checkpoint(self, command_id: str, now: float) -> Decision:
        self._time(now)
        if self._state.status != "running" or command_id != self.command_id:
            # Ignore stale/misrouted positive acknowledgements while still
            # processing timers and protective conditions on the active motion.
            return self._monitor(now)
        self._state = self._supervisor.finish(now)
        self._close_motion(now, self._state)
        if self._state.status == "finished":
            if self._effect_timeout is not None:
                self._verify_until = now + self._effect_timeout
            return self._verify(now)
        return self._state

    def _verify(self, now: float) -> Decision:
        step = self.task.steps[self._index]
        missing = {}
        for effect in step.effects:
            assessment = self.memory.assess(self.subject, effect, now, captured_after=self._started)
            if assessment.state != "supported":
                missing[effect.key] = f"{effect.key}: {assessment.state} ({assessment.reason})"
        if missing:
            self._state = self._recheck_order(Decision("verifying", "; ".join(missing.values()), tuple(missing)))
            return self._state
        self._index += 1
        self._executions[-1].outcome = "effects_observed"
        status = "done" if self._index == len(self.task.steps) else "ready"
        self._state = Decision(status, f"observed effects of {step.move.name}")
        return self._state

    def cancel(self, now: float) -> Decision:
        """End an attempt, including one waiting for missing effect evidence."""
        self._time(now)
        if self._state.status not in ("done", "fault", "stopped"):
            decision = self._supervisor.interrupt("task cancelled", now)
            self._close_motion(now, decision)
            self._state = decision if decision.status == "fault" else Decision("stopped", "task cancelled")
        return self._state

    def consolidate(self, store: ExperienceStore, scene: str, split: str) -> tuple[Episode, ...]:
        """Replay the bounded numeric trace offline, before reviewing candidate rules."""
        if self._state.status not in ("done", "stopped"):
            raise RuntimeError("complete or cancel the task before consolidation")
        if self._trace_truncated:
            raise RuntimeError("incomplete learning trace; exclude this attempt")
        self._sealed = True

        def outcome(key: str, sample_id: str, event_at: float, measured_at: float) -> tuple[bool, str]:
            used = [run for run in self._executions
                    if run.command.issued_at < measured_at
                    and (run.ended_at is None or run.ended_at >= event_at)
                    and any(obs.key == key and obs.sample_id == sample_id for obs in run.command.evidence)]
            if not used:
                return False, "unknown"
            outcomes = {run.outcome for run in used}
            return True, outcomes.pop() if len(outcomes) == 1 else "mixed"

        recorder = Recorder(store, scene, split, self.task.skill, self.context,
                            rule_scope=self._rule_scope, execution_lookup=outcome)
        with store.batch():
            return self._replay_measurements(recorder)

    def _replay_measurements(self, recorder: Recorder) -> tuple[Episode, ...]:
        memory = WorkingMemory()
        declared = [req for step in self.task.steps for req in (*step.move.requirements, *step.effects)]
        declared.extend(req for req, _ in self.task.drift_events)
        checks = {}
        for key in self._estimate_keys:
            rules = list(dict.fromkeys(req for req in declared if req.key == key))
            if not any(req.max_drift is not None for req in rules):
                tolerance = min(p.tolerance for p in self.task.probes if p.key == key)
                rules.append(Requirement(key, DEFAULT_PAIR_MAX_AGE, max_drift=tolerance))
            checks[key] = rules

        recorded = []

        def capture_group(item):
            return item.captured_at, item.key

        ordered = sorted(self._trace, key=capture_group)
        for (at, key), group in groupby(ordered, key=capture_group):
            observations = []
            invalidated = False
            for item in group:
                if isinstance(item, Observation):
                    observations.append(item)
                    continue
                if item.invalidates:
                    memory.invalidate(self.subject, key, at)
                    invalidated = True
                if item.probe is None:
                    recorder.invalidate(key, at)
                else:
                    recorder.event(item.probe.event, at, key, item.probe.tolerance)
            # Acquisitions at an invalidation cutoff cannot serve as either endpoint.
            if invalidated or not observations:
                continue
            # All packets for this acquisition time are now available offline.
            for obs in observations:
                memory.observe(obs)
            assessments = [memory.assess_recorded(self.subject, req, at, received_by=self._clock)
                           for req in checks[key]]
            if any(check.state != "supported" for check in assessments):
                recorder.invalidate(key, at)
                continue
            sample = assessments[0].target_sample()
            assert sample.estimate is not None
            if sample.captured_at == at:
                episode = recorder.measure(key, sample.estimate, sample.sample_id, at)
                if episode is not None:
                    recorded.append(episode)
        return tuple(recorded)
