from dataclasses import replace
from itertools import permutations
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from robot_memory.demo import SimulatedDriver, _learn
from robot_memory.evidence import Observation
from robot_memory.learning import Candidate, ExperienceStore
from robot_memory.runtime import Session
from robot_memory.tasks import PLACEMENT, pose


def pose_read(session, at, value, source="depth", *, received=None):
    received = at if received is None else received
    sample = Observation("cart", "pose", True, at, received, source,
                         f"{source}/{at}/{value}", value)
    session.observe(sample, received)


def position_after_event(task, store):
    run = Session(task, "cart", "mobile_cart", SimulatedDriver(), store)
    pose_read(run, 0, 0.42)
    run.event("occlusion", 0.1, 0.1)
    return run.memory.assess("cart", pose, 0.1).state


class EvidenceAndScopeTests(unittest.TestCase):
    def test_ambiguous_before_or_after_never_completes_a_pair(self):
        for at in (0.0, 0.2):
            for order in permutations((0.42, 0.48)):
                with self.subTest(at=at, order=order), ExperienceStore(":memory:") as store:
                    run = Session(PLACEMENT, "cart", "bench", SimulatedDriver())
                    if at == 0.2:
                        pose_read(run, 0, 0.42)
                        run.event("occlusion", 0.1, 0.1)
                    for value in order:
                        pose_read(run, at, value)
                    self.assertEqual(run.memory.assess("cart", pose, at).state, "conflict")
                    if at == 0:
                        run.event("occlusion", 0.1, 0.1)
                    pose_read(run, 0.3, 0.50)
                    run.event("occlusion", 0.4, 0.4)
                    pose_read(run, 0.5, 0.57)
                    run.cancel(0.6)
                    pairs = run.consolidate(store, "scene", "train")
                    self.assertEqual([(p.before_sample, p.after_sample) for p in pairs],
                                     [("depth/0.3/0.5", "depth/0.5/0.57")])

    def test_current_conflicting_source_vetoes_later_measurement(self):
        with ExperienceStore(":memory:") as store:
            run = Session(PLACEMENT, "cart", "bench", SimulatedDriver())
            pose_read(run, 0, 0.42, "camera")
            run.event("occlusion", 0.1, 0.1)
            pose_read(run, 0.2, 0.55, "lidar")
            self.assertEqual(run.memory.assess("cart", pose, 0.2).state, "conflict")
            run.cancel(0.3)
            self.assertEqual(run.consolidate(store, "scene", "train"), ())

    def test_usable_ties_choose_same_raw_sample_in_both_orders(self):
        for order in permutations(((0.48, "camera"), (0.49, "lidar"))):
            with self.subTest(order=order), ExperienceStore(":memory:") as store:
                run = Session(PLACEMENT, "cart", "bench", SimulatedDriver())
                pose_read(run, 0, 0.42, "camera")
                run.event("occlusion", 0.1, 0.1)
                for value, source in order:
                    pose_read(run, 0.2, value, source, received=0.3)
                live = run.memory.assess("cart", pose, 0.3).target_sample()
                run.cancel(0.3)
                pair, = run.consolidate(store, "scene", "train")
                self.assertEqual(pair.after_sample, live.sample_id)
                self.assertEqual(pair.after_sample, "lidar/0.2/0.49")

    def test_negative_or_missing_sample_blocks_learning(self):
        for affirmative in (True, False):
            with self.subTest(affirmative=affirmative), ExperienceStore(":memory:") as store:
                run = Session(PLACEMENT, "cart", "bench", SimulatedDriver())
                pose_read(run, 0, 0.42)
                run.event("occlusion", 0.1, 0.1)
                pose_read(run, 0.2, 0.48)
                run.observe(Observation("cart", "pose", affirmative, 0.2, 0.3, "other", "other"), 0.3)
                expected = "unknown" if affirmative else "conflict"
                self.assertEqual(run.memory.assess("cart", pose, 0.3).state, expected)
                run.cancel(0.3)
                self.assertEqual(run.consolidate(store, "scene", "train"), ())

    def test_replay_preserves_receipt_order_for_equivalent_tied_raw_samples(self):
        with ExperienceStore(":memory:") as store:
            run = Session(PLACEMENT, "cart", "bench", SimulatedDriver())
            pose_read(run, 0, 0.42)
            run.event("occlusion", 0.1, 0.1)
            for receipt, sample in ((0.21, "z-first"), (0.23, "a-later")):
                run.observe(Observation("cart", "pose", True, 0.2, receipt, "depth", sample, 0.48), receipt)
            self.assertEqual(run.memory.assess("cart", pose, 0.23).target_sample().sample_id, "z-first")
            run.cancel(0.3)
            pair, = run.consolidate(store, "scene", "train")
            self.assertEqual(pair.after_sample, "z-first")

    def test_changed_skill_cannot_inherit_prior_rule_or_votes(self):
        with ExperienceStore(":memory:") as store:
            _learn(store)
            self.assertEqual(position_after_event(PLACEMENT, store), "unknown")
            renamed = replace(PLACEMENT, instruction="同一技能的另一名称")
            self.assertEqual(position_after_event(renamed, store), "unknown")
            relaxed = replace(PLACEMENT, probes=(replace(PLACEMENT.probes[0], tolerance=0.10),))
            for task in (relaxed, replace(PLACEMENT, revision="camera-calibration-2")):
                self.assertEqual(position_after_event(task, store), "supported")
                rule = Candidate(task.skill, "mobile_cart", "occlusion", "pose", task.rule_scope)
                self.assertIn("0 train", store.promote(rule).reason)

    def test_retrain_new_scope_and_rollback_separately(self):
        with ExperienceStore(":memory:") as store:
            _learn(store)
            new = replace(PLACEMENT, probes=(replace(PLACEMENT.probes[0], tolerance=0.10),))
            for n, split in enumerate(("train", "train", "holdout", "holdout")):
                run = Session(new, "cart", "mobile_cart", SimulatedDriver(), store)
                pose_read(run, 0, 0.42, source=f"camera-{n}")
                run.event("occlusion", 0.1, 0.1)
                pose_read(run, 0.2, 0.60, source=f"camera-{n}")
                run.cancel(0.3)
                pair, = run.consolidate(store, f"new-{n}", split)
            self.assertEqual(pair.rule_scope, new.rule_scope)
            self.assertTrue(store.promote(pair.candidate).accepted)
            self.assertEqual(position_after_event(new, store), "unknown")
            self.assertTrue(store.rollback(new.skill, "mobile_cart", "occlusion", "pose", new.rule_scope))
            self.assertEqual(position_after_event(new, store), "supported")
            self.assertEqual(position_after_event(PLACEMENT, store), "unknown")

    def test_legacy_database_remains_readable_but_does_not_authorize_a_new_session(self):
        with TemporaryDirectory() as directory:
            path = Path(directory, "old.sqlite")
            db = sqlite3.connect(path)
            try:
                db.executescript("""
                    CREATE TABLE episodes (seq INTEGER PRIMARY KEY, id TEXT UNIQUE, scene TEXT,
                        split TEXT, skill TEXT, context TEXT, event TEXT, key TEXT, before_error REAL,
                        tolerance REAL, executed INTEGER, outcome TEXT, before_sample TEXT, after_sample TEXT);
                    CREATE TABLE rule_versions (version INTEGER PRIMARY KEY, skill TEXT, context TEXT,
                        event TEXT, key TEXT, action TEXT, evidence_through INTEGER, reason TEXT);
                    INSERT INTO rule_versions VALUES
                        (1,'place_bin','mobile_cart','occlusion','pose','promote',1,'legacy');
                    INSERT INTO episodes VALUES (1,'old','old-scene','train','place_bin','mobile_cart',
                        'occlusion','pose',0.06,0.02,0,'unknown','old-a','old-b');
                """)
            finally:
                db.close()
            legacy = Candidate("place_bin", "mobile_cart", "occlusion", "pose")
            for _ in range(2):
                with ExperienceStore(path) as store:
                    self.assertTrue(store.status(legacy).active)
                    self.assertIn("1 train", store.review(legacy).reason)
                    current = replace(legacy, rule_scope=PLACEMENT.rule_scope)
                    self.assertFalse(store.status(current).active)
                    self.assertIn("0 train", store.review(current).reason)
                    self.assertEqual(position_after_event(PLACEMENT, store), "supported")
