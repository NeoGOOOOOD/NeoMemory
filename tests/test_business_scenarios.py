import contextlib
import io
import json
import unittest

from robot_memory.demo import main
from robot_memory.scenarios import business_scenarios
from robot_memory.tasks import LIBRARY


class BusinessScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = business_scenarios()

    def test_skills_are_available_by_instruction(self):
        for label in ("出库贴单", "配送柜交付", "茶叶定量分装"):
            with self.subTest(label=label):
                self.assertEqual(LIBRARY.interpret(label).audit(), ())

    def test_label_commands_follow_independent_evidence(self):
        trials = {(r["case"], r["policy"]): r for r in self.report["parcel_label"]}
        # (single-reader command time, two-reader command time, intended order matches).
        cases = {"双源一致": (0.02, 0.02, True), "错读帧被转发": (0.02, None, False),
                 "补到独立读数": (0.02, 0.09, True), "两源相互矛盾": (None, None, False),
                 "共用订单映射错误": (0.02, 0.02, False)}
        self.assertEqual(len(trials), 2 * len(cases))
        for case, (single, double, matches) in cases.items():
            for policy, expected_at in (("1来源", single), ("2来源", double)):
                with self.subTest(case=case, policy=policy):
                    row = trials[case, policy]
                    starts = [c for c in row["commands"] if c["action"] == "start"]
                    expected = [] if expected_at is None else [("apply_label", expected_at)]
                    self.assertEqual([(c["segment"], c["issued_at"]) for c in starts], expected)
                    self.assertEqual(row["wrong_label"], bool(starts) and not matches)
                    self.assertEqual(row["status"] == "done", bool(starts) and matches)
                    if starts and policy == "2来源":
                        samples = {obs["sample_id"] for obs in starts[0]["evidence"]}
                        self.assertGreaterEqual(len(samples), 2)

    def test_locker_dispatch_confirmation_and_timeout(self):
        cases = {r["case"]: r for r in self.report["locker_handoff"]}
        expected = {"正常交付": ("done", 0.12), "入柜证明延迟": ("done", 0.17),
                    "只有旧占用记录": ("stopped", None), "投放中撤销预约": ("stopped", None),
                    "柜门未关": ("blocked", None), "业务回执缺失": ("stopped", 0.12)}
        self.assertEqual(set(cases), set(expected))
        for case, (status, confirmation_time) in expected.items():
            with self.subTest(case=case):
                row = cases[case]
                self.assertEqual(row["status"], status)
                starts = [(c["segment"], c["issued_at"]) for c in row["commands"] if c["action"] == "start"]
                commands = [("deposit", 0.02)]
                if confirmation_time is not None:
                    commands.append(("confirm_delivery", confirmation_time))
                self.assertEqual(starts, commands)
                stops = [c["exit_action"] for c in row["commands"] if c["action"] == "stop"]
                self.assertEqual(stops, ["pause_transfer"] if case == "投放中撤销预约" else [])
        for case in ("只有旧占用记录", "入柜证明延迟"):
            self.assertEqual(cases[case]["after_deposit"], "verifying")
        self.assertIn("timed out", cases["业务回执缺失"]["trace"][-1]["reason"])

    def test_packing_uses_dispatched_tare_and_independent_weight_check(self):
        self.assertEqual(self.report["calibration"],
                         {"training_scenes": 2, "holdout_scenes": 2, "active_rule": "tray_swapped → tare_g"})
        cases = {"混用盘变重": (88, 100, 1), "混用盘变轻": (108, 100, 1),
                 "混用盘同重": (100, 100, 1), "标准盘同重": (100, 100, 0),
                 "标准盘异常变重": (88, 88, 0), "混用盘复秤偏高": (88, 104, 1)}
        trials = {(r["case"], r["policy"]): r for r in self.report["tea_packing"]}
        self.assertEqual(len(trials), 2 * len(cases))
        for case, (baseline, learned, reads) in cases.items():
            for policy, net, expected_reads in (("原有规则", baseline, 0), ("启用学习", learned, reads)):
                with self.subTest(case=case, policy=policy):
                    row = trials[case, policy]
                    command, = row["commands"]
                    self.assertEqual((command["action"], command["segment"]), ("start", "fill_by_weight"))
                    self.assertEqual(100 + command["targets"]["tare_g"] - row["actual_tare_g"], net)
                    self.assertEqual((row["net_g"], row["rechecks"]), (net, expected_reads))
                    self.assertEqual(row["first_attempt"], "blocked" if expected_reads else "running")
                    self.assertEqual(row["out_of_spec"], abs(net - 100) > 2)
                    self.assertEqual(row["status"], "stopped" if abs(net - 100) > 2 else "done")

    def test_scenario_cli_exports_reproducible_json(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(["--scenarios", "--json"])
        self.assertEqual(json.loads(output.getvalue()), self.report)
