"""Reproduce the controls and known limitations discussed in ANALYSIS.md."""

from robot_memory.demo import SimulatedDriver, _learn
from robot_memory.evaluation import _trial, evaluate
from robot_memory.evidence import Observation
from robot_memory.learning import Candidate, ExperienceStore
from robot_memory.runtime import Session
from robot_memory.tasks import PLACEMENT, pose, within_reach


class HandwrittenRule:
    """Supply one fixed answer through the same rule lookup used at task binding."""

    def active_rules(self, skill, context, event, rule_scope):
        if (skill, context, event, rule_scope) == (PLACEMENT.skill, "mobile_cart", "occlusion", PLACEMENT.rule_scope):
            return ("pose",)
        return ()


def compare_handwritten_rule():
    learned = evaluate()["policies"]["learned"]["trials"]
    manual = HandwrittenRule()
    matches = 0
    for row in learned:
        replay = _trial("learned", manual, row["context"], row["event"], row["shift_m"],
                        row["read_ms"] / 1000, row["noise_m"], 0.5)
        matches += replay == row
    print(f"等价人工规则与学习规则逐项相同的回放数：{matches}/{len(learned)}")


def compare_tied_readings(order):
    states, errors = [], []
    with ExperienceStore(":memory:") as store:
        for index, split in enumerate(("train", "train", "holdout", "holdout")):
            scene = f"scene-{index}"
            run = Session(PLACEMENT, "cart", "mobile_cart", SimulatedDriver())
            def read(stamp, label, value):
                reading = Observation("cart", "pose", True, stamp, stamp,
                                      "depth", f"{scene}/{label}", value)
                run.observe(reading, stamp)

            read(0, "baseline", 0.42)
            run.event("occlusion", 0.1, 0.1)
            for value in order:
                read(0.2, f"after-{value}", value)
            states.append(run.memory.assess("cart", pose, 0.2).state)
            run.cancel(0.25)
            episodes = run.consolidate(store, scene, split)
            errors.extend(round(ep.before_error * 1000) for ep in episodes)
        rule = Candidate(PLACEMENT.skill, "mobile_cart", "occlusion", "pose", PLACEMENT.rule_scope)
        accepted = store.promote(rule).accepted
    print(f"输入顺序 {order}，现场判断 {states}，入库误差（毫米）{errors}，启用 {accepted}")


def timing_and_bias():
    with ExperienceStore(":memory:") as store:
        _learn(store)
        for policy, shift, read_time, bias in (
            ("learned", 0.06, 0.084, 0.0),
            ("learned", 0.06, 0.086, 0.0),
            ("authored", 0.0, 0.01, 0.025),
            ("learned", 0.0, 0.01, 0.025),
        ):
            row = _trial(policy, store, "mobile_cart", "occlusion", shift, read_time, bias, 0.5)
            elapsed = str(row["elapsed_ms"]) + " ms" if row["on_time"] else "限时内未完成"
            print(f"{policy} 位移 {shift} m，读取 {row['read_ms']} ms，偏差 {bias} m，"
                  f"{elapsed}，错坐标下放 {row['wrong_target']}")


def stationary_noise():
    run = Session(PLACEMENT, "cart", "fixed_cart", SimulatedDriver())
    run.observe(Observation("cart", "within_reach", True, 0, 0, "encoder", "reach"), 0)
    for stamp, reading in ((0.01, 0.408), (0.02, 0.432)):
        run.observe(Observation("cart", "pose", True, stamp, stamp,
                                "depth", f"pose-{stamp}", reading), stamp)
    state = run.memory.assess("cart", within_reach, 0.02).state
    print(f"静止目标读数 0.408、0.432 米，原可达性证据状态 {state}")


if __name__ == "__main__":
    compare_handwritten_rule()
    compare_tied_readings((0.48, 0.42))
    compare_tied_readings((0.42, 0.48))
    timing_and_bias()
    stationary_noise()
