"""Declarative task knowledge shared by the planner, executor and event handler."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite

from .control import Segment
from .evidence import Requirement


@dataclass(frozen=True)
class Step:
    move: Segment
    effects: tuple[Requirement, ...]


@dataclass(frozen=True)
class Probe:
    """Compare estimates around this event, using the physical units of the key."""
    event: str
    key: str
    tolerance: float

    def __post_init__(self):
        if not self.event or not self.key or not isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("Invalid comparison probe")


@dataclass(frozen=True)
class Task:
    skill: str
    instruction: str
    steps: tuple[Step, ...]
    # An observed event revokes only the listed facts for this task subject.
    invalidations: tuple[tuple[str, str], ...] = ()
    probes: tuple[Probe, ...] = ()
    # A measured displacement can report an existing world event.
    drift_events: tuple[tuple[Requirement, str], ...] = ()
    # (upstream fact, dependent fact); invalidation propagates along these edges.
    dependencies: tuple[tuple[str, str], ...] = ()
    # Bump when the meaning of inputs changes outside this declaration (e.g. calibration).
    revision: str = ""

    def __post_init__(self):
        if not isinstance(self.revision, str):
            raise ValueError("revision must be a string")
        if not self.skill or not self.instruction or not self.steps:
            raise ValueError("A task needs a name, an instruction and at least one step")
        if any(not step.effects for step in self.steps):
            raise ValueError("Each step needs an observable completion condition")
        if len({step.move.name for step in self.steps}) != len(self.steps):
            raise ValueError("Step names must be unique within a task")
        for requirement, event in self.drift_events:
            if requirement.max_drift is None or (event, requirement.key) not in self.invalidations:
                raise ValueError("A displacement needs a numeric tolerance and a declared invalidation event")
        if len({req.key for req, _ in self.drift_events}) != len(self.drift_events):
            raise ValueError("Only one displacement event may be bound to a measured key")
        for upstream, downstream in self.dependencies:
            if not isinstance(upstream, str) or not upstream.strip() or not isinstance(downstream, str) or not downstream.strip():
                raise ValueError("Dependency names must be nonempty strings")

    @property
    def rule_scope(self) -> str:
        """Identify the declaration used to collect and apply experience."""
        definition = asdict(self)
        del definition["instruction"]  # A display label has no decision semantics.
        encoded = json.dumps(definition, sort_keys=True, separators=(",", ":")).encode()
        return sha256(encoded).hexdigest()

    def affected(self, event: str, learned: tuple[str, ...] = ()) -> frozenset[str]:
        roots = {key for name, key in self.invalidations if name == event}
        return self.closure(roots.union(learned))

    def closure(self, roots: set[str]) -> frozenset[str]:
        """Return the roots and every fact invalidated through a declared edge."""
        children: dict[str, set[str]] = {}
        for parent, child in self.dependencies:
            children.setdefault(parent, set()).add(child)
        affected = set(roots)
        pending = list(affected)
        while pending:
            unseen = children.get(pending.pop(), set()) - affected
            affected.update(unseen)
            pending.extend(unseen)
        return frozenset(affected)

    def audit(self) -> tuple[str, ...]:
        """Report dead-end dependency branches and impossible launch windows."""
        relevant = {req.key for step in self.steps for req in (*step.move.requirements, *step.effects)}
        relevant.update(p.key for p in self.probes)
        relevant.update(req.key for req, _ in self.drift_events)
        nodes = {key for edge in self.dependencies for key in edge}
        roots = {key for _, key in self.invalidations}
        issues = [f"{key}: no path to a task condition or measurement"
                  for key in sorted(roots | nodes) if self.closure({key}).isdisjoint(relevant)]
        for step in self.steps:
            for req in step.move.requirements:
                if req.max_age < step.move.horizon:
                    issues.append(f"{step.move.name}/{req.key}: evidence expires before the segment deadline")
        return tuple(issues)


class TaskLibrary:
    """Exact task labels resolve to authored skills with observable goal conditions."""

    def __init__(self, tasks: tuple[Task, ...]):
        self._tasks = {task.instruction: task for task in tasks}
        if len(self._tasks) != len(tasks) or len({t.skill for t in tasks}) != len(tasks):
            raise ValueError("Task labels and skill IDs must be unique")

    def interpret(self, instruction: str) -> Task:
        try:
            return self._tasks[instruction.strip()]
        except KeyError:
            raise ValueError(f"未识别任务，请明确任务类型。已登记：{'、'.join(self._tasks)}") from None


# Times are illustrative simulation seconds. Each skill/robot must provide its own.
identified = Requirement("identified", 8.0)
holding = Requirement("holding", 2.0)
_PLACEMENT_TOLERANCE_M = 0.02
pose = Requirement("pose", 1.2, max_drift=_PLACEMENT_TOLERANCE_M)
within_reach = Requirement("within_reach", 2.0)
supported = Requirement("supported", 1.0)
released = Requirement("released", 1.0)
clear = Requirement("path_clear", 0.8)
at_exit = Requirement("at_exit", 1.0)

PLACEMENT = Task("place_bin", "放置料盒", (
    Step(Segment("approach", (identified, holding), 0.4, "halt_and_hold"), (within_reach,)),
    Step(Segment("lower", (identified, holding, within_reach, pose), 0.4, "halt_and_hold"),
         (supported,)),
    Step(Segment("release", (identified, within_reach, pose, supported), 0.3, "hold_position"),
         (supported, released)),
), (("cart_moved", "pose"), ("tracking_lost", "identified"), ("tracking_lost", "pose")),
    (Probe("occlusion", "pose", _PLACEMENT_TOLERANCE_M),), ((pose, "cart_moved"),),
    (("pose", "within_reach"), ("pose", "supported")))

NAVIGATION = Task("traverse", "通过通道", (
    Step(Segment("cross", (identified, clear), 0.3, "brake"), (at_exit,)),
), (("path_changed", "path_clear"), ("tracking_lost", "identified")))

PARCEL_LABEL = Task("parcel_label", "出库贴单", (
    Step(Segment("apply_label", (Requirement("order_matches", 1, min_sources=2),),
                 0.2, "pause_labeller"), (Requirement("label_verified", 1),)),
))

_reservation = Requirement("locker_reserved", 2)
_inside = Requirement("parcel_inside", 1)
LOCKER_HANDOFF = Task("locker_handoff", "配送柜交付", (
    Step(Segment("deposit", (_reservation, Requirement("bay_open", 1)), 0.25, "pause_transfer"),
         (_inside,)),
    Step(Segment("confirm_delivery", (_reservation, _inside, Requirement("door_closed", 1)),
                 0.2, "hold_confirmation"), (Requirement("receipt_saved", 1),)),
), invalidations=(("reservation_withdrawn", "locker_reserved"),))

_tare = Requirement("tare_g", 1, max_drift=2)
TEA_PACKING = Task("tea_packing", "茶叶定量分装", (
    Step(Segment("fill_by_weight", (Requirement("scale_ready", 1), _tare),
                 0.3, "close_feeder"), (Requirement("net_weight_ok", 1),)),
), probes=(Probe("tray_swapped", "tare_g", 2),))

LIBRARY = TaskLibrary((PLACEMENT, NAVIGATION, PARCEL_LABEL, LOCKER_HANDOFF, TEA_PACKING))
