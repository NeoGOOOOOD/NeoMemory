"""Paired deterministic replays against the public decision and learning interfaces."""

from dataclasses import replace
from itertools import product

from .demo import Scene, _learn
from .evidence import Observation, Requirement, WorkingMemory
from .learning import ExperienceStore
from .tasks import PLACEMENT


def _trial(policy, store, context, event, shift, read_time, noise, deadline):
    scene = Scene("evaluation", "放置料盒", "cart", context,
                  store if policy == "learned" else None,
                  task=_full_check_task() if policy == "full" else PLACEMENT)
    initial_x = 0.42
    actual_x = initial_x + shift
    for key in ("identified", "holding"):
        scene.read(0, key, key)
    scene.read(0, "pose", "depth", estimate=initial_x)
    scene.advance(0.02)
    scene.read(0.10, "within_reach", "encoder")
    scene.checkpoint(0.12)
    scene.event(0.20, event)
    now = 0.21
    reads = 0
    wrong_target = False
    status = scene.advance(now)
    while status.status == "blocked" and now <= deadline:
        for key in status.missing:
            now = round(now + read_time, 6)
            if now > deadline:
                break
            estimate = actual_x + noise if key == "pose" else None
            scene.read(now, key, key if key != "pose" else "depth", estimate=estimate)
            reads += 1
        if now <= deadline:
            status = scene.advance(now)
    if now <= deadline and status.status == "running":
        target = scene.driver.commands[-1]["targets"]["pose"]
        wrong_target = abs(target - actual_x) > PLACEMENT.probes[0].tolerance
        if now + 0.05 <= deadline:
            scene.read(now + 0.04, "supported", "load", value=not wrong_target)
            status = scene.checkpoint(now + 0.05)
            if status.status == "ready" and now + 0.06 <= deadline:
                status = scene.advance(now + 0.06)
                if status.status == "running" and now + 0.12 <= deadline:
                    scene.read(now + 0.10, "supported", "load")
                    scene.read(now + 0.11, "released", "grip")
                    status = scene.checkpoint(now + 0.12)
    finished = status.status == "done"
    if not finished:
        scene.session.cancel(deadline)
    return {"context": context, "event": event, "shift_m": shift, "read_ms": round(1000 * read_time),
            "noise_m": noise, "rechecks": reads, "wrong_target": wrong_target,
            "on_time": finished, "elapsed_ms": round((now + 0.12 if finished else deadline) * 1000)}


def _full_check_task():
    # All conditions consumed by the next (lowering) command, even if unrelated.
    conditions = PLACEMENT.steps[1].move.requirements
    return replace(PLACEMENT, invalidations=PLACEMENT.invalidations + tuple(
        (event, req.key) for event in ("occlusion", "cart_moved") for req in conditions))


def _source_checks():
    results = {}
    for label, second_id in (("two_acquisitions", "lidar-frame"), ("one_frame_forwarded", "frame")):
        memory = WorkingMemory()
        inputs = (("camera", "frame"), ("second-channel", second_id))
        for source, sample in inputs:
            memory.observe(Observation("cart", "located", True, 0, 0, source, sample))
        check = memory.assess("cart", Requirement("located", 1, min_sources=2), 0)
        results[label] = {"channel_count_accepts": len({source for source, _ in inputs}) >= 2,
                          "evidence_check_accepts": check.state == "supported"}
    return results


def _late_event_checks():
    rows = []
    for delay in (0.01, 0.12):
        scene = Scene("late-event", "通过通道", "door", "hall", None)
        scene.read(0, "identified", "marker")
        scene.read(0, "path_clear", "lidar")
        scene.advance(0.02)
        occurred = 0.05
        delivered = occurred + delay
        decision = scene.session.event("path_changed", occurred, delivered)
        exit_ack = scene.driver.commands[-1]["action"] == "stop" and decision.status == "stopped"
        rows.append({"delivery_delay_ms": round(delay * 1000),
                     "exit_request_delay_ms": round((delivered - occurred) * 1000) if exit_ack else None,
                     "exit_acknowledged": exit_ack})
    return rows


def evaluate():
    """Same worlds, skills, sensors and deadline; only event recheck policy differs."""
    deadline = 0.50
    worlds = (("mobile_cart", "cart_moved", 0.06),
              ("mobile_cart", "occlusion", 0.06),
              ("mobile_cart", "occlusion", 0.0),
              ("fixed_cart", "occlusion", 0.0))
    results = {}
    with ExperienceStore(":memory:") as store:
        if not _learn(store)["promoted"]:
            raise RuntimeError("calibration did not produce the expected rule")
        for policy in ("full", "authored", "learned"):
            trials = [_trial(policy, store, context, event, shift, read_time, noise, deadline)
                      for (context, event, shift), read_time, noise
                      in product(worlds, (0.01, 0.08), (-0.005, 0.005))]
            results[policy] = {
                "trials": trials, "count": len(trials),
                "on_time": sum(t["on_time"] for t in trials),
                "wrong_targets": sum(t["wrong_target"] for t in trials),
                "rechecks": sum(t["rechecks"] for t in trials),
                "stationary_rechecks": sum(t["rechecks"] for t in trials if t["shift_m"] == 0),
            }
    return {"deadline_ms": round(deadline * 1000), "policies": results, "sources": _source_checks(),
            "late_events": _late_event_checks(), "task_issues": PLACEMENT.audit()}


def print_evaluation(report):
    print(f"同场景模拟对照，任务限时 {report['deadline_ms']} 毫秒")
    print("策略          限时完成   错坐标下放   已完成复测   静止时复测")
    labels = {"full": "全量复核", "authored": "人工规则", "learned": "人工＋学习"}
    for key, row in report["policies"].items():
        print(f"{labels[key]}       {row['on_time']:2}/{row['count']}         "
              f"{row['wrong_targets']:2}           {row['rechecks']:2}           {row['stationary_rechecks']:2}")
    print("双来源核验（同一原始帧转发 / 两次独立采集）")
    for label in ("one_frame_forwarded", "two_acquisitions"):
        result = report["sources"][label]
        print(f"  {label}: 按通道计数={result['channel_count_accepts']}, 按来源核验={result['evidence_check_accepts']}")
    print("通道变化发生至请求退出的模拟耗时（毫秒）",
          [row["exit_request_delay_ms"] for row in report["late_events"]])
