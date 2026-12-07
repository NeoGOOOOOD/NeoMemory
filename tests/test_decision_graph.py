import unittest
from dataclasses import replace
from itertools import permutations

from robot_memory import Observation, Requirement, Segment, Session, Step, Task
from robot_memory.demo import SimulatedDriver
from robot_memory.evaluation import evaluate
from robot_memory.tasks import NAVIGATION


class GraphTests(unittest.TestCase):
    def test_late_refutation_revokes_only_older_descendant_proofs(self):
        step = Step(Segment("place", (Requirement("support", 2), Requirement("id", 2)), 0.2, "hold"),
                    (Requirement("placed", 2),))
        task = Task("place", "place", (step,), dependencies=(("track", "pose"), ("pose", "support")))
        inputs = (("id", True, 0.1), ("track", False, 0.2), ("support", True, 0.1))
        # All six possible arrival orders describe one physical history.
        for sequence in permutations(inputs):
            with self.subTest(sequence=sequence):
                run = Session(task, "cart", "room", SimulatedDriver())
                for i, (key, value, acquired) in enumerate(sequence):
                    arrived = 0.3 + i / 10
                    run.observe(Observation("cart", key, value, acquired, arrived, "sensor", key), arrived)
                self.assertEqual(run.advance(0.6).missing, ("support",))
                run.observe(Observation("cart", "support", True, 0.4, 0.7, "sensor", "fresh"), 0.7)
                self.assertEqual(run.advance(0.7).status, "running")
                stopped = run.observe(Observation("cart", "track", False, 0.72, 0.75, "sensor", "lost"), 0.75)
                self.assertEqual(stopped.status, "stopped")

    def test_missing_conditions_follow_dependency_order_and_cycles_terminate(self):
        keys = ("effect", "b", "a")
        step = Step(Segment("use", tuple(Requirement(k, 1) for k in keys), 0.2, "hold"),
                    (Requirement("done", 1),))
        task = Task("use", "use", (step,), dependencies=(("a", "b"), ("b", "a"), ("b", "effect")))
        run = Session(task, "cart", "test", SimulatedDriver())
        self.assertEqual(run.advance(0).missing, ("b", "a", "effect"))
        self.assertFalse(task.audit())
        bad = replace(task, dependencies=(("a", "typo"),),
                      steps=(replace(step, move=replace(step.move, horizon=2)),))
        self.assertTrue(any("typo" in problem for problem in bad.audit()))
        self.assertTrue(any("deadline" in problem for problem in bad.audit()))

    def test_verification_timeout_uses_receipt_time_without_restarting_wait(self):
        for at, expected in ((0.5, "done"), (0.51, "stopped")):
            driver = SimulatedDriver()
            run = Session(NAVIGATION, "door", "test", driver, effect_timeout=0.25)
            for key in ("identified", "path_clear"):
                run.observe(Observation("door", key, True, 0, 0, "sensor", key), 0)
            run.advance(0.01)
            self.assertEqual(run.checkpoint(run.command_id, 0.25).missing, ("at_exit",))
            self.assertEqual(run.advance(0.4).status, "verifying")
            result = run.observe(Observation("door", "at_exit", True, 0.45, at, "sensor", "exit"), at)
            self.assertEqual(result.status, expected)
            self.assertEqual(run.advance(0.6).status, expected)
            self.assertEqual(len(driver.commands), 1)

    def test_paired_evaluation_counts_action_errors_and_costs(self):
        report = evaluate()
        full, authored, learned = (report["policies"][k] for k in ("full", "authored", "learned"))
        def cases(row):
            return [(t["context"], t["event"], t["shift_m"], t["read_ms"], t["noise_m"]) for t in row["trials"]]
        self.assertEqual(cases(full), cases(authored))
        self.assertEqual(cases(full), cases(learned))
        self.assertGreater(authored["wrong_targets"], learned["wrong_targets"])
        self.assertGreater(learned["on_time"], full["on_time"])
        self.assertGreater(learned["stationary_rechecks"], authored["stationary_rechecks"])
        self.assertFalse(report["sources"]["one_frame_forwarded"]["evidence_check_accepts"])
        self.assertTrue(report["sources"]["two_acquisitions"]["evidence_check_accepts"])
        self.assertTrue(all(row["exit_acknowledged"] for row in report["late_events"]))
