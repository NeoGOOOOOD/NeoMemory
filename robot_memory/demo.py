"""Repeatable simulated scenes exercising the public decision and learning APIs."""

import argparse
import json
from pathlib import Path

from .evidence import Observation
from .learning import ExperienceStore
from .runtime import Session
from .tasks import LIBRARY


class SimulatedDriver:
    """Log dispatched commands. Sensors and checkpoint acknowledgements are separate inputs."""

    def __init__(self):
        self.commands = []

    def start(self, command):
        self.commands.append({
            "action": "start", "id": command.id, "segment": command.segment.name,
            "subject": command.subject, "issued_at": command.issued_at, "deadline": command.deadline,
            "targets": dict(command.targets),
            "evidence": [{"key": obs.key, "source": obs.source, "sample_id": obs.sample_id,
                          "captured_at": obs.captured_at, "estimate": obs.estimate}
                         for obs in command.evidence],
        })

    def stop(self, command, exit_action):
        self.commands.append({"action": "stop", "id": command.id, "segment": command.segment.name,
                              "exit_action": exit_action})


class Scene:
    def __init__(self, name, instruction, subject, context, store, *, task=None, effect_timeout=None):
        self.name = name
        self.subject = subject
        self.driver = SimulatedDriver()
        self.session = Session(task or LIBRARY.interpret(instruction), subject, context, self.driver,
                               store, effect_timeout=effect_timeout)
        self.steps = []

    def log(self, at, operation, decision):
        self.steps.append({"at": at, "operation": operation, "status": decision.status,
                           "reason": decision.reason})
        return decision

    def read(self, at, key, source, *, value=True, estimate=None, sample_id=None):
        sample = Observation(self.subject, key, value, at, at, source,
                             sample_id if sample_id is not None else f"{self.name}/{source}/{key}/{at}")
        decision = self.session.observe(sample, at, estimate=estimate)
        return self.log(at, f"observe {key}", decision)

    def event(self, at, name):
        return self.log(at, f"event {name}", self.session.event(name, at, at))

    def advance(self, at):
        return self.log(at, "advance", self.session.advance(at))

    def checkpoint(self, at):
        command_id = self.session.command_id
        if command_id is None:
            raise RuntimeError(f"{self.name}: no active command to acknowledge at {at}")
        return self.log(at, "checkpoint", self.session.checkpoint(command_id, at))

    def report(self):
        return {"trace": self.steps, "commands": self.driver.commands,
                "final_status": self.steps[-1]["status"]}


def _learn(store):
    # The four fixtures represent different simulated scenes with preassigned splits.
    fixtures = (
        ("train-west", "train", 0.42, 0.48), ("train-east", "train", 0.53, 0.49),
        ("holdout-south", "holdout", 0.80, 0.88), ("holdout-north", "holdout", 0.66, 0.60),
    )
    episodes = []
    for label, split, before, after in fixtures:
        scene = Scene(f"demo-calibration-{label}", "放置料盒", "cart-3", "mobile_cart", store)
        scene.read(0.0, "pose", "depth", estimate=before)
        scene.event(0.1, "occlusion")
        scene.read(0.2, "pose", "depth", estimate=after)
        scene.session.cancel(0.2)
        episodes.extend(scene.session.consolidate(store, scene.name, split))
    if not episodes:
        raise RuntimeError("Demonstration produced no measured episodes")
    first = episodes[0]
    candidate = first.candidate
    decision = store.promote(candidate)
    return {
        "promoted": decision.accepted, "reason": decision.reason,
        "active_keys": list(store.active_rules(first.skill, first.context, first.event, first.rule_scope)),
        "episodes": [
            {"scene": ep.scene, "split": ep.split, "before_error_m": ep.before_error,
             "tolerance_m": ep.tolerance, "outcome": ep.outcome,
             "before_sample": ep.before_sample, "after_sample": ep.after_sample}
            for ep in episodes
        ],
    }


def _placement(name, context, store, *, move_during_lowering=False):
    scene = Scene(name, "放置料盒", "cart-3", context, store)
    scene.read(0.0, "identified", "label-reader")
    scene.read(0.0, "holding", "grip")
    scene.read(0.0, "pose", "depth", estimate=0.42)
    scene.advance(0.05)
    scene.read(0.12, "within_reach", "arm-encoder")
    scene.checkpoint(0.15)
    scene.event(0.20, "occlusion")
    # The mobile cart moved during occlusion. Both policy variants see
    # the same world. Only a requested remeasurement reveals its new x.
    actual_x = 0.48 if context == "mobile_cart" else 0.42
    first_attempt = scene.advance(0.21)
    if first_attempt.status == "blocked":
        scene.read(0.25, "pose", "depth", estimate=actual_x)
        scene.read(0.255, "within_reach", "arm-encoder")
        scene.advance(0.26)
    if move_during_lowering:
        scene.event(0.30, "cart_moved")
    else:
        lower = scene.driver.commands[-1]
        if lower["segment"] != "lower" or lower["action"] != "start":
            raise RuntimeError("expected a dispatched lower command")
        contact = abs(lower["targets"]["pose"] - actual_x) <= 0.02
        scene.read(0.38, "supported", "load-cell", value=contact)
        scene.checkpoint(0.40)
        if contact:
            scene.advance(0.42)
            # The release segment requires fresh support AND release observations.
            scene.read(0.50, "supported", "load-cell")
            scene.read(0.51, "released", "grip")
            scene.checkpoint(0.52)
    return {**scene.report(), "first_lower_attempt": first_attempt.status}


def _navigation(store):
    scene = Scene("demo-navigation", "通过通道", "passage-2", "hallway", store)
    scene.read(0.0, "identified", "marker")
    scene.read(0.0, "path_clear", "lidar")
    scene.advance(0.02)
    # A drive acknowledgement alone does not establish arrival.
    scene.checkpoint(0.12)
    scene.read(0.14, "at_exit", "exit-marker")
    return scene.report()


def run_demo(db: str | Path = ":memory:") -> dict:
    """Run the same occlusion before/after learning plus two scope/control checks."""
    baseline = _placement("demo-baseline", "mobile_cart", None)
    with ExperienceStore(db) as store:
        return {
            "learning": _learn(store),
            "baseline": baseline,
            "learned": _placement("demo-learned", "mobile_cart", store),
            "fixed_cart": _placement("demo-fixed", "fixed_cart", store),
            "in_motion": _placement("demo-stop", "mobile_cart", store, move_during_lowering=True),
            "navigation": _navigation(store),
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description="机器人双记忆决策演示，输入与驱动均为模拟。")
    parser.add_argument("--json", action="store_true", help="输出完整的决策与动作记录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--db", default=":memory:", help="将模拟经验保存到指定的演示专用 SQLite 文件")
    mode.add_argument("--evaluate", action="store_true", help="比较三种复核策略的完成率、错误和成本")
    mode.add_argument("--scenarios", action="store_true", help="回放出库贴单、配送柜交付和茶叶分装")
    args = parser.parse_args(argv)
    if args.scenarios:
        from .scenarios import business_scenarios, print_scenarios
        report = business_scenarios()
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print_scenarios(report)
        return
    if args.evaluate:
        from .evaluation import evaluate, print_evaluation
        report = evaluate()
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print_evaluation(report)
        return
    result = run_demo(args.db)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print("模拟实验：四个场景分别在遮挡前后采样，放置容差为 2 厘米。")
    for episode in result["learning"]["episodes"]:
        error_cm = episode["before_error_m"] * 100
        print(f"  {episode['scene']} ({episode['split']}) 位姿偏差 {error_cm:.1f} 厘米")
    print("移动推车遮挡后复测位置的规则：" + ("已通过验证" if result["learning"]["promoted"] else "未通过验证"))
    labels = {"running": "已启动", "blocked": "等待补测", "done": "已完成",
              "stopped": "已中止", "verifying": "等待承托确认，夹爪保持闭合"}
    for label, key in (("学习前", "baseline"), ("学习后", "learned"), ("固定推车对照", "fixed_cart")):
        report = result[key]
        attempt = report["first_lower_attempt"]
        final = report["final_status"]
        lower = next(cmd for cmd in report["commands"] if cmd["segment"] == "lower")
        pose = next(item for item in lower["evidence"] if item["key"] == "pose")
        print(f"{label}：遮挡后首次下放{labels.get(attempt, attempt)}，"
              f"实际下放指令使用的位置为 {pose['estimate']:.2f} 米，任务{labels.get(final, final)}")
    exits = [c["exit_action"] for c in result["in_motion"]["commands"] if c["action"] == "stop"]
    final = result["in_motion"]["final_status"]
    print(f"下放中检测到移动：任务{labels.get(final, final)}，驱动退出动作 {', '.join(exits)}")
    final = result["navigation"]["final_status"]
    print(f"通道任务{labels.get(final, final)}。完整决策记录可用 --json 查看。")
