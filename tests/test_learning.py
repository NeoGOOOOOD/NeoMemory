from dataclasses import astuple, replace
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from robot_memory.learning import Candidate, Episode, ExperienceStore


RULE = Candidate("move", "corridor", "occlusion", "clearance")


def observation(scene, split="train", **changes):
    episode = Episode(scene, scene, split, RULE.skill, RULE.context, RULE.event, RULE.key,
                      before_error=0.5, tolerance=0.2,
                      executed=False, outcome="unknown",
                      before_sample=f"{scene}/old", after_sample=f"{scene}/recheck")
    return replace(episode, **changes)


def supply_evidence(store):
    for scene in ("train-a", "train-b"):
        store.record(observation(scene))
    for scene in ("hold-a", "hold-b"):
        store.record(observation(scene, "holdout"))


class LearningTests(unittest.TestCase):
    def test_later_counterexample_is_visible_and_rollback_is_explicit(self):
        with ExperienceStore(":memory:") as store:
            supply_evidence(store)
            store.promote(RULE)
            self.assertEqual(store.status(RULE).new_counterexamples, 0)
            store.record(observation("new-scene", "holdout", before_error=0.1))
            status = store.status(RULE)
            self.assertTrue(status.active)
            self.assertEqual(status.new_counterexamples, 1)
            store.record(observation("new-scene", "holdout", id="second", before_error=0.05,
                                     before_sample="second-a", after_sample="second-b"))
            store.record(observation("new-site", "train"))
            later = store.status(RULE)
            self.assertEqual((later.new_counterexamples, later.new_counterexample_scenes, later.new_scenes),
                             (2, 1, 2))
            self.assertFalse(status.review.accepted)
            store.rollback(*astuple(RULE))
            self.assertFalse(store.status(RULE).active)

    def test_review_uses_disjoint_scene_votes(self):
        with ExperienceStore(":memory:") as store:
            first = observation("train-a")
            store.record(first)
            store.record(replace(first, id="another-row"))
            for scene in ("hold-a", "hold-b"):
                store.record(observation(scene, "holdout"))
            result = store.promote(RULE)
            self.assertFalse(result.accepted)
            self.assertIn("1 train and 2 holdout", result.reason)
            with self.assertRaises(ValueError):
                store.record(replace(first, id="leak", split="holdout", key="other"))
            store.record(observation("train-b"))
            self.assertTrue(store.review(RULE).accepted)
            self.assertEqual(store.active_rules(*astuple(RULE)[:3]), ())

    def test_counterexample_at_tol_cannot_be_outvoted(self):
        with ExperienceStore(":memory:") as store:
            supply_evidence(store)
            store.record(observation("hold-b", "holdout", id="neutral", before_error=0.2,
                                     executed=True, outcome="success",
                                     before_sample="h0", after_sample="h1"))
            for index in range(3):
                store.record(observation(f"fresh-{index}", "holdout"))
            review = store.promote(RULE)
            self.assertFalse(review.accepted)
            self.assertIn("hold-b", review.reason)
            self.assertEqual(store.active_rules(*astuple(RULE)[:3]), ())

    def test_identity_and_sample_provenance(self):
        with ExperienceStore(":memory:") as store:
            first = observation("scene")
            store.record(first)
            store.record(first)
            with self.assertRaises(ValueError):
                store.record(replace(first, before_error=0.1))
            for changes in ({"before_sample": ""}, {"after_sample": first.before_sample},
                            {"scene": "duplicate-scene"}, {"outcome": "success"},
                            {"before_error": float("inf")}, {"tolerance": -1.0}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    store.record(replace(first, id="new", **changes))
            store.record(replace(first, id="legacy", before_sample="", after_sample=""))
            self.assertFalse(store.review(RULE).accepted)
            with self.assertRaisesRegex(ValueError, "sample"):
                store.record(observation("other", "holdout", before_sample=first.after_sample))

    def test_scoped_versions_survive_reopen_and_rollback(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "memory.sqlite"
            with ExperienceStore(path) as store:
                supply_evidence(store)
                self.assertTrue(store.promote(RULE).accepted)
                self.assertTrue(store.promote(RULE).accepted)
            with ExperienceStore(path) as store:
                self.assertEqual(store.active_rules("move", "corridor", "occlusion"),
                                 ("clearance",))
                self.assertEqual(store.active_rules("move", "lobby", "occlusion"), ())
                self.assertEqual(store.active_rules("move", "corridor", "rain"), ())
                self.assertEqual(store.active_rules("lift", "corridor", "occlusion"), ())
                self.assertFalse(store.rollback("move", "lobby", "occlusion", "clearance"))
                self.assertTrue(store.rollback(*astuple(RULE)))
                self.assertFalse(store.rollback(*astuple(RULE)))
            with ExperienceStore(path) as store:
                self.assertEqual(store.active_rules(*astuple(RULE)[:3]), ())
            db = sqlite3.connect(path)
            try:
                versions = db.execute("SELECT action, evidence_through FROM rule_versions "
                                      "ORDER BY version").fetchall()
                self.assertEqual(versions, [("promote", 4), ("rollback", 4)])
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
