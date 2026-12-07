import unittest
from unittest.mock import Mock, patch

from robot_memory.learning import Candidate, ExperienceStore
from robot_memory.recorder import Recorder


class RecorderTests(unittest.TestCase):
    def setUp(self):
        self.store = self.enterContext(ExperienceStore(":memory:"))
        self.rec = self.recorder("scene-a")

    def recorder(self, scene, split="train"):
        return Recorder(self.store, scene, split, "lift", "bench", max_age=2)

    def test_uses_real_pair_and_stores_even_neutral_example(self):
        self.assertIsNone(self.rec.measure("width", 7.5, "frame-1", 1))
        self.assertTrue(self.rec.event("bump", 2, "width", tolerance=0.5))
        self.assertIsNone(self.rec.measure("height", 9, "frame-other", 2.5))
        ep = self.rec.measure("width", 7.75, "frame-2", 3)
        self.assertEqual((ep.before_error, ep.before_sample, ep.after_sample),
                         (0.25, "frame-1", "frame-2"))
        self.assertEqual((ep.executed, ep.outcome), (False, "unknown"))
        review = self.store.review(Candidate("lift", "bench", "bump", "width"))
        self.assertIn("counterexample", review.reason)
        replay = self.recorder("scene-a")
        replay.measure("width", 7.5, "frame-1", 1)
        replay.event("bump", 2, "width", 0.5)
        self.assertEqual(replay.measure("width", 7.75, "frame-2", 3), ep)

    def test_every_scene_can_automatically_contribute_a_vote(self):
        for scene, split in (("t1", "train"), ("t2", "train"),
                             ("h1", "holdout"), ("h2", "holdout")):
            r = self.recorder(scene, split)
            r.measure("width", 7, scene + "-1", 0)
            r.event("bump", 0.5, "width", 0.5)
            r.measure("width", 9, scene + "-2", 1)
        self.assertTrue(self.store.promote(Candidate("lift", "bench", "bump", "width")).accepted)

    def test_overlapping_events_discard_pair_until_renewal(self):
        for other in ("bump", "slip"):
            with self.subTest(other=other):
                r = self.recorder(other)
                r.measure("width", 7, other + "-a", 0)
                self.assertTrue(r.event("bump", 0.2, "width", 1))
                self.assertFalse(r.event(other, 0.3, "width", 1))
                self.assertFalse(r.event("bump", 0.4, "width", 1))
                self.assertIsNone(r.measure("width", 5, other + "-b", 1))
                self.assertTrue(r.event("bump", 1.2, "width", 1))
                self.assertEqual(r.measure("width", 9, other + "-c", 1.4).before_error, 4)

    def test_missing_stale_and_replayed_samples_do_not_anchor(self):
        r = self.rec
        self.assertFalse(r.event("bump", 0, "width", 1))
        r.measure("width", 8, "a", 1)
        self.assertFalse(r.event("bump", 4, "width", 1))
        self.assertIsNone(r.measure("width", 6, "b", 5))
        self.assertTrue(r.event("bump", 6, "width", 1))
        self.assertIsNone(r.measure("width", 0, "b", 6.5))  # rewrapped old sample
        self.assertIsNone(r.measure("width", 0, "late", 5.5))
        self.assertIsNone(r.measure("width", 0, "simultaneous", 6))
        self.assertIsNone(r.measure("width", 3, "c", 9))  # expired interval
        self.assertTrue(r.event("bump", 10, "width", 1))
        self.assertEqual(r.measure("width", 4, "d", 11).before_sample, "c")

    def test_failed_persistence_retries_same_pair(self):
        self.rec.measure("width", 1, "a", 0)
        self.rec.event("bump", 1, "width", 0.5)
        with patch.object(self.store, "record", side_effect=RuntimeError("unavailable")):
            with self.assertRaises(RuntimeError):
                self.rec.measure("width", 3, "b", 2)
        self.assertEqual(self.rec.measure("width", 3, "b", 2).before_error, 2)

    def test_execution_lookup_runs_only_for_a_valid_pair(self):
        lookup = Mock(return_value=(True, "completed"))
        recorder = Recorder(self.store, "audit", "train", "lift", "bench", execution_lookup=lookup)
        recorder.measure("width", 3, "a", 1)
        recorder.event("bump", 2, "width", 0.1)
        recorder.measure("width", 3, "duplicate", 2)
        lookup.assert_not_called()
        episode = recorder.measure("width", 5, "b", 3)
        lookup.assert_called_once_with("width", "a", 2, 3)
        self.assertEqual((episode.executed, episode.outcome), (True, "completed"))
        self.store.record(episode)  # exact replay matches the persisted outcome


if __name__ == "__main__":
    unittest.main()
