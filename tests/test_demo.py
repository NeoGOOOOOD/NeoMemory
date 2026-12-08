import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from robot_memory.demo import main, run_demo
from robot_memory.learning import ExperienceStore
from robot_memory.tasks import PLACEMENT


class DemoTests(unittest.TestCase):
    def test_rule_changes_actual_dispatch_and_preserves_unrelated_context(self):
        result = run_demo()
        self.assertEqual(result["baseline"]["first_lower_attempt"], "running")
        self.assertEqual(result["learned"]["first_lower_attempt"], "blocked")
        self.assertEqual(result["fixed_cart"]["first_lower_attempt"], "running")
        self.assertEqual(result["baseline"]["final_status"], "verifying")
        self.assertEqual([c["segment"] for c in result["baseline"]["commands"]], ["approach", "lower"])
        for name in ("learned", "fixed_cart"):
            report = result[name]
            self.assertEqual(report["final_status"], "done")
            self.assertEqual([c["segment"] for c in report["commands"] if c["action"] == "start"],
                             ["approach", "lower", "release"])
        trace = result["learned"]["trace"]
        blocked = next(i for i, item in enumerate(trace) if item["status"] == "blocked")
        self.assertIn("within_reach", trace[blocked]["reason"])
        self.assertEqual(trace[blocked + 1]["operation"], "observe pose")
        self.assertEqual(trace[blocked + 2]["operation"], "observe within_reach")
        self.assertEqual(trace[blocked + 3]["status"], "running")

        for name, expected_at, expected_x in (("baseline", 0.0, 0.42), ("learned", 0.25, 0.48)):
            lower = next(cmd for cmd in result[name]["commands"] if cmd["segment"] == "lower")
            pose = next(obs for obs in lower["evidence"] if obs["key"] == "pose")
            self.assertEqual(pose["estimate"], expected_x)
            self.assertEqual(pose["captured_at"], expected_at)
            self.assertIn(f"/depth/pose/{expected_at}", pose["sample_id"])
            self.assertGreaterEqual(lower["issued_at"], pose["captured_at"])
            self.assertAlmostEqual(lower["deadline"] - lower["issued_at"], 0.4)

    def test_movement_mid_segment_stops_exact_active_command(self):
        report = run_demo()["in_motion"]
        self.assertEqual(report["final_status"], "stopped")
        self.assertEqual([c["action"] for c in report["commands"]], ["start", "start", "stop"])
        start, stop = report["commands"][-2:]
        self.assertEqual((start["id"], start["segment"]), (stop["id"], "lower"))
        self.assertEqual(stop["exit_action"], "halt_and_hold")

    def test_navigation_waits_for_observed_exit_after_checkpoint(self):
        nav = run_demo()["navigation"]
        self.assertEqual(nav["final_status"], "done")
        self.assertEqual([c["segment"] for c in nav["commands"]], ["cross"])
        checkpoint = next(item for item in nav["trace"] if item["operation"] == "checkpoint")
        self.assertEqual(checkpoint["status"], "verifying")

    def test_persistent_replay_stores_the_same_four_observation_pairs(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "learning.sqlite")
            first = run_demo(path)["learning"]
            self.assertEqual(first, run_demo(path)["learning"])
            self.assertTrue(first["promoted"])
            self.assertEqual(sorted(ep["split"] for ep in first["episodes"]),
                             ["holdout", "holdout", "train", "train"])
            self.assertTrue(all(ep["outcome"] == "unknown" for ep in first["episodes"]))
            self.assertTrue(all(ep["before_sample"] != ep["after_sample"] for ep in first["episodes"]))
            with ExperienceStore(path) as store:
                self.assertEqual(store.active_rules("place_bin", "mobile_cart", "occlusion", PLACEMENT.rule_scope), ("pose",))
                self.assertEqual(store.active_rules("place_bin", "fixed_cart", "occlusion", PLACEMENT.rule_scope), ())

    def test_json_output_can_be_consumed_without_parsing_console_text(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(["--json"])
        self.assertTrue(json.loads(output.getvalue())["learning"]["promoted"])


if __name__ == "__main__":
    unittest.main()
