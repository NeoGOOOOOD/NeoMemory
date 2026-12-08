from dataclasses import replace
import unittest

from robot_memory.control import Segment
from robot_memory.demo import Scene, SimulatedDriver
from robot_memory.evidence import Observation, Requirement
from robot_memory.learning import Candidate, Episode, ExperienceStore
from robot_memory.runtime import Session
from robot_memory.tasks import LIBRARY, Probe, Step, Task


def reading(key, at, *, subject="target", estimate=None, sample_id=None):
    return Observation(subject, key, True, at, at, "sensor", sample_id or f"{key}.{at}", estimate)


class SessionTests(unittest.TestCase):
    def test_dependency_propagates_learned_events_and_terminates_on_cycles(self):
        base = LIBRARY.interpret("放置料盒")
        task = replace(base, dependencies=base.dependencies + (("supported", "pose"),))
        self.assertEqual(task.affected("occlusion", ("pose",)),
                         frozenset(("pose", "within_reach", "supported")))
        scene = Scene("dependency", "放置料盒", "cart", "mobile_cart", None)
        scene.read(0, "pose", "camera", estimate=0.42)
        scene.read(0, "within_reach", "encoder")
        scene.read(0, "supported", "load")
        scene.event(0.1, "cart_moved")
        for key in ("pose", "within_reach", "supported"):
            self.assertEqual(scene.session.memory.assess("cart", Requirement(key, 2), 0.1).state, "unknown")
    def test_stale_effect_and_unmatched_ack_cannot_advance_plan(self):
        driver = SimulatedDriver()
        session = Session(LIBRARY.interpret("通过通道"), "target", "room", driver)
        for key in ("identified", "path_clear", "at_exit"):
            session.observe(reading(key, 0), 0)
        self.assertEqual(session.advance(0.02).status, "running")
        token = session.command_id
        self.assertEqual(session.checkpoint("another command", 0.1).status, "running")
        self.assertEqual(session.checkpoint(token, 0.12).status, "verifying")
        self.assertEqual(session.advance(0.13).status, "verifying")
        self.assertEqual(session.observe(reading("at_exit", 0.14), 0.14).status, "done")
        self.assertEqual(session.advance(0.15).status, "done")
        self.assertEqual(len(driver.commands), 1)

    def test_related_sources_remain_one_vote_when_confirming_effects(self):
        effect = Requirement("seen", 2, min_sources=2)
        step = Step(Segment("inspect", (), 1, "stop"), (effect,))
        driver = SimulatedDriver()
        next_step = Step(Segment("report", (), 1, "stop"), (Requirement("reported", 2),))
        session = Session(Task("inspect", "检查", (step, next_step), ()),
                          "target", "bench", driver)

        def report(source, sample, at):
            return session.observe(replace(reading("seen", at, sample_id=sample), source=source), at)

        report("camera", "shared", 0)
        report("forwarder", "shared", 0)
        report("independent", "old", 0)
        session.advance(0.1)
        report("camera", "new1", 0.2)
        report("forwarder", "new2", 0.3)
        self.assertEqual(session.checkpoint(session.command_id, 0.4).status, "verifying")
        self.assertEqual(report("independent", "new3", 0.5).status, "ready")
        self.assertEqual([command["segment"] for command in driver.commands], ["inspect"])
        self.assertEqual(session.advance(0.6).status, "running")

    def test_missing_pose_or_no_event_drift_changes_driver_commands(self):
        scene = Scene("drift", "放置料盒", "cart", "mobile_cart", None)
        for key in ("identified", "holding", "pose"):
            scene.read(0, key, "sensor")
        scene.advance(0.01)
        scene.read(0.1, "within_reach", "sensor")
        scene.checkpoint(0.11)
        self.assertEqual(scene.advance(0.12).status, "blocked")
        scene.read(0.13, "pose", "sensor", estimate=0.42)
        self.assertEqual(scene.advance(0.14).status, "running")
        self.assertEqual(scene.driver.commands[-1]["targets"]["pose"], 0.42)
        self.assertEqual(scene.read(0.15, "pose", "sensor", estimate=0.48).status, "stopped")
        self.assertEqual(scene.driver.commands[-1]["exit_action"], "halt_and_hold")
        self.assertEqual(scene.advance(0.16).status, "stopped")

    def test_position_change_after_lowering_requires_new_contact_and_reach(self):
        scene = Scene("between-steps", "放置料盒", "cart", "mobile_cart", None)
        for key in ("identified", "holding"):
            scene.read(0, key, "sensor")
        scene.read(0, "pose", "camera", estimate=0.42)
        scene.advance(0.01)
        scene.read(0.1, "within_reach", "encoder")
        scene.checkpoint(0.11)
        scene.advance(0.12)
        scene.read(0.15, "supported", "load-cell")
        scene.checkpoint(0.16)
        for at, position in ((0.17, 0.43), (0.18, 0.439), (0.19, 0.45)):
            scene.read(at, "pose", "camera", estimate=position)
        self.assertEqual(scene.advance(0.20).status, "blocked")
        scene.read(0.21, "within_reach", "encoder")
        self.assertEqual(scene.advance(0.22).status, "blocked")
        self.assertEqual([c["segment"] for c in scene.driver.commands], ["approach", "lower"])
        scene.read(0.23, "supported", "load-cell")
        self.assertEqual(scene.advance(0.24).status, "running")
        self.assertEqual(scene.driver.commands[-1]["targets"]["pose"], 0.45)

    def test_learning_sorts_late_events_and_audits_actual_use_of_old_estimate(self):
        task = Task("align", "对齐", (Step(Segment("align", (Requirement("x", 2, max_drift=0.02),),
                    1.0, "hold"), (Requirement("aligned", 1),)),), (), (Probe("blind", "x", 0.02),))
        session = Session(task, "target", "bench", SimulatedDriver())
        session.observe(reading("x", 0, estimate=0.42), 0)
        session.advance(0.1)
        self.assertEqual(session.observe(reading("x", 0.4, estimate=0.48), 0.4).status, "stopped")
        session.event("blind", at=0.2, now=0.5)
        with ExperienceStore(":memory:") as store:
            episode, = session.consolidate(store, "experiment", "train")
            self.assertTrue(episode.executed)
            self.assertEqual(episode.outcome, "interrupted")
            self.assertAlmostEqual(episode.before_error, 0.06)
            self.assertEqual(session.consolidate(store, "experiment", "train"), (episode,))
            with self.assertRaises(RuntimeError):
                session.event("blind", 0.6, 0.6)

    def test_reported_move_then_pose_reacquisition_preserves_new_reach_check(self):
        scene = Scene("announced", "放置料盒", "cart", "mobile_cart", None)
        for key in ("identified", "holding"):
            scene.read(0, key, "sensor")
        scene.read(0, "pose", "camera", estimate=0.42)
        scene.advance(0.01)
        scene.read(0.05, "within_reach", "encoder")
        scene.checkpoint(0.06)
        scene.event(0.10, "cart_moved")
        scene.read(0.11, "within_reach", "encoder")
        scene.read(0.12, "pose", "camera", estimate=0.51)
        self.assertEqual(scene.advance(0.13).status, "running")

    def test_incomplete_trace_cannot_become_training_data(self):
        session = Session(LIBRARY.interpret("放置料盒"), "target", "bench", SimulatedDriver(),
                          trace_limit=2)
        session.observe(reading("pose", 0, estimate=0.4), 0)
        session.event("occlusion", 0.1, 0.1)
        session.observe(reading("pose", 0.2, estimate=0.5), 0.2)
        session.cancel(0.3)
        with ExperienceStore(":memory:") as store:
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                session.consolidate(store, "truncated", "train")

    def test_known_move_does_not_teach_occlusion_even_if_report_arrives_late(self):
        scene = Scene("confounded", "放置料盒", "target", "bench", None)
        scene.read(0, "pose", "camera", estimate=0.42)
        scene.event(0.1, "occlusion")
        scene.read(0.3, "pose", "camera", estimate=0.48)
        scene.session.event("cart_moved", at=0.2, now=0.4)
        scene.session.cancel(0.4)
        with ExperienceStore(":memory:") as store:
            self.assertEqual(scene.session.consolidate(store, "confounded", "train"), ())

    def test_rejected_second_pair_cannot_commit_first_pair(self):
        scene = Scene("batch", "放置料盒", "target", "bench", None)
        for idx in range(2):
            scene.read(idx, "pose", "camera", estimate=0.42)
            scene.event(idx + 0.1, "occlusion")
            scene.read(idx + 0.3, "pose", "camera", estimate=0.48)
        scene.session.cancel(2)
        candidate = Candidate("place_bin", "bench", "occlusion", "pose", scene.session.task.rule_scope)
        with ExperienceStore(":memory:") as store:
            store.record(Episode("old", "other", "holdout", "other", "bench", "occlusion", "pose",
                                 0.06, 0.02, False, "unknown", "old-frame", "batch/camera/pose/1.3"))
            with self.assertRaisesRegex(ValueError, "different scenes"):
                scene.session.consolidate(store, "new", "train")
            self.assertIn("0 train", store.review(candidate).reason)

    def test_inconsistent_raw_value_faults_active_motion(self):
        scene = Scene("bad-packet", "通过通道", "target", "passage", None)
        scene.read(0, "identified", "sensor")
        scene.session.observe(reading("path_clear", 0, estimate=1, sample_id="frame"), 0)
        scene.advance(0.01)
        conflict = reading("path_clear", 0, estimate=2, sample_id="frame")
        self.assertEqual(scene.session.observe(conflict, 0.02).status, "fault")
        self.assertEqual(scene.driver.commands[-1]["exit_action"], "brake")


if __name__ == "__main__":
    unittest.main()
