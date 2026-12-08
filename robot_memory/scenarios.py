"""Deterministic business replays. The simulated world is separate from the decision inputs."""

from dataclasses import replace

from .demo import Scene
from .learning import ExperienceStore
from .tasks import LOCKER_HANDOFF, PARCEL_LABEL, TEA_PACKING


def _result(scene, case, policy, **metrics):
    return {
        "case": case, "policy": policy, "status": scene.session.state.status, **metrics,
        "commands": [{k: v for k, v in cmd.items() if k != "id"} for cmd in scene.driver.commands],
        "trace": scene.steps,
    }


def _label(case, actual_order, independent, readers):
    task = PARCEL_LABEL
    if readers == 1:
        step, = task.steps
        match, = step.move.requirements
        move = replace(step.move, requirements=(replace(match, min_sources=1),))
        task = replace(task, steps=(replace(step, move=move),))
    scene = Scene(case, task.instruction, "box-7", "dispatch", None, task=task, effect_timeout=0.10)
    expected_order = "order-A"
    # The first scanner reports order-A even in the deliberately misread cases.
    frame = f"{case}/barcode-frame"
    scene.read(0, "order_matches", "scanner", sample_id=frame)
    scene.read(0, "order_matches", "forwarder", sample_id=frame)
    if independent in ("initial", "shared_catalog"):
        match = actual_order == expected_order or independent == "shared_catalog"
        scene.read(0, "order_matches", "rfid", value=match)
    first = scene.advance(0.02)
    if independent == "late":
        scene.read(0.08, "order_matches", "rfid", value=actual_order == expected_order)
        scene.advance(0.09)
    issued = any(cmd["action"] == "start" and cmd["segment"] == "apply_label"
                 for cmd in scene.driver.commands)
    if scene.session.command_id is not None:
        scene.read(0.12, "label_verified", "exit-reader", value=actual_order == expected_order)
        scene.checkpoint(0.14)
        scene.advance(0.26)
    return _result(scene, case, f"{readers}来源", first_attempt=first.status,
                   actual_order=actual_order, label_order=expected_order,
                   wrong_label=issued and actual_order != expected_order)


def _locker(case):
    scene = Scene(case, LOCKER_HANDOFF.instruction, "locker-4", "office", None, effect_timeout=0.15)
    scene.read(0, "locker_reserved", "dispatcher")
    scene.read(0, "bay_open", "door-switch")
    if case in ("只有旧占用记录", "入柜证明延迟"):
        scene.read(0, "parcel_inside", "shelf-reader")
    scene.advance(0.02)
    if case == "投放中撤销预约":
        scene.event(0.06, "reservation_withdrawn")
        scene.advance(0.08)
        return _result(scene, case, "回执与效果核验")

    if case in ("正常交付", "业务回执缺失", "柜门未关"):
        scene.read(0.08, "parcel_inside", "shelf-reader")
    after_deposit = scene.checkpoint(0.10)
    scene.read(0.11, "door_closed", "door-switch", value=case != "柜门未关")
    scene.advance(0.12)
    if case == "入柜证明延迟":
        scene.read(0.16, "parcel_inside", "shelf-reader")
        scene.advance(0.17)
    if scene.session.command_id is not None:
        if case != "业务回执缺失":
            scene.read(0.20, "receipt_saved", "locker-service")
        scene.checkpoint(0.22)
    scene.advance(0.40)
    return _result(scene, case, "回执与效果核验", after_deposit=after_deposit.status)


def _learn_tare(store):
    fixtures = (("train-a", "train", 18, 25), ("train-b", "train", 30, 20),
                ("holdout-c", "holdout", 16, 22), ("holdout-d", "holdout", 28, 19))
    episodes = []
    for name, split, before, after in fixtures:
        scene = Scene(name, TEA_PACKING.instruction, name, "mixed_trays", None)
        scene.read(0, "tare_g", "scale", estimate=before)
        scene.event(0.1, "tray_swapped")
        scene.read(0.2, "tare_g", "scale", estimate=after)
        scene.session.cancel(0.3)
        pair, = scene.session.consolidate(store, name, split)
        episodes.append(pair)
    candidate = episodes[0].candidate
    review = store.promote(candidate)
    if not review.accepted:
        raise RuntimeError(review.reason)
    return {"training_scenes": len({p.scene for p in episodes if p.split == "train"}),
            "holdout_scenes": len({p.scene for p in episodes if p.split == "holdout"}),
            "active_rule": f"{candidate.event} → {candidate.key}"}


def _pack(case, context, actual_tare, bias, store):
    scene = Scene(case, TEA_PACKING.instruction, "tea-100", context, store, effect_timeout=0.10)
    scene.read(0, "scale_ready", "scale-controller")
    scene.read(0, "tare_g", "scale", estimate=20)
    scene.event(0.10, "tray_swapped")
    first = scene.advance(0.11)
    rechecks = 0
    if "tare_g" in first.missing:
        scene.read(0.16, "tare_g", "scale", estimate=actual_tare + bias)
        rechecks += 1
        scene.advance(0.17)
    net = None
    if scene.session.command_id is not None:
        # Feeder stops at requested net plus commanded tare; the checkweigher uses the true tray.
        command = scene.driver.commands[-1]
        gross = 100 + command["targets"]["tare_g"]
        net = gross - actual_tare
        scene.read(0.21, "net_weight_ok", "checkweigher", value=abs(net - 100) <= 2)
        scene.checkpoint(0.23)
        scene.advance(0.35)
    return _result(scene, case, "启用学习" if store is not None else "原有规则",
                   actual_tare_g=actual_tare, recheck_bias_g=bias, first_attempt=first.status,
                   rechecks=rechecks, net_g=net, out_of_spec=net is not None and abs(net - 100) > 2)


def business_scenarios():
    label_worlds = (("双源一致", "order-A", "initial"), ("错读帧被转发", "order-B", "absent"),
                    ("补到独立读数", "order-A", "late"), ("两源相互矛盾", "order-B", "initial"),
                    ("共用订单映射错误", "order-B", "shared_catalog"))
    packing_worlds = (("混用盘变重", "mixed_trays", 32, 0), ("混用盘变轻", "mixed_trays", 12, 0),
                      ("混用盘同重", "mixed_trays", 20, 0), ("标准盘同重", "uniform_trays", 20, 0),
                      ("标准盘异常变重", "uniform_trays", 32, 0),
                      ("混用盘复秤偏高", "mixed_trays", 32, 4))
    locker_cases = ("正常交付", "只有旧占用记录", "入柜证明延迟", "投放中撤销预约", "柜门未关", "业务回执缺失")
    with ExperienceStore(":memory:") as store:
        calibration = _learn_tare(store)
        packing = [_pack(*world, rules) for world in packing_worlds for rules in (None, store)]
    return {"parcel_label": [_label(*world, readers) for world in label_worlds for readers in (1, 2)],
            "locker_handoff": [_locker(case) for case in locker_cases],
            "tea_packing": packing, "calibration": calibration}


def print_scenarios(report):
    print("出库贴单 · 单来源与双来源")
    for row in report["parcel_label"]:
        print(f"  {row['case']} / {row['policy']}：首次 {row['first_attempt']}，"
              f"结束 {row['status']}，错误贴单 {int(row['wrong_label'])}")
    print("配送柜交付 · 投放、关门、业务回执")
    for row in report["locker_handoff"]:
        actions = " → ".join(cmd["action"] + " " + cmd["segment"] for cmd in row["commands"])
        print(f"  {row['case']}：{row['status']}，{actions}")
    print("茶叶分装 · 标称 100 克，允许偏差 2 克")
    for row in report["tea_packing"]:
        print(f"  {row['case']} / {row['policy']}：{row['status']}，"
              f"净重 {row['net_g']} 克，复秤 {row['rechecks']} 次")
