"""Learn a scoped instruction to recheck a key when an event occurs.

A candidate needs at least two train scenes and two disjoint holdout scenes.
Every matching observation in each scene must have a finite nonnegative
old-prediction error strictly greater than its tolerance. Repeating a scene
cannot increase its vote. Unexecuted actions have unknown outcomes; their
independent remeasurements still test the old prediction.

The caller supplies independent scene identities, preassigned splits, comparable
errors, and tolerances. Optional sample IDs must be distinct and provided as a
pair. Each identified acquisition may belong to only one scene. IDs cannot detect correlated
scenes or confirm a separate physical measurement. This gate supplies neither a statistical guarantee
nor a causal conclusion about action outcomes. Rules stay active until explicit
rollback. Evidence and rule changes are append-only through the store API.
"""

from dataclasses import astuple, dataclass
from contextlib import contextmanager
from math import isfinite
from pathlib import Path
import sqlite3


@dataclass(frozen=True)
class Episode:
    id: str
    scene: str
    split: str
    skill: str
    context: str
    event: str
    key: str
    before_error: float
    tolerance: float
    executed: bool
    outcome: str
    before_sample: str = ""
    after_sample: str = ""
    rule_scope: str = ""

    @property
    def candidate(self) -> "Candidate":
        return Candidate(self.skill, self.context, self.event, self.key, self.rule_scope)


@dataclass(frozen=True)
class Candidate:
    skill: str
    context: str
    event: str
    key: str
    rule_scope: str = ""


@dataclass(frozen=True)
class Review:
    accepted: bool
    reason: str


@dataclass(frozen=True)
class RuleStatus:
    active: bool
    review: Review
    new_counterexamples: int
    new_scenes: int = 0
    new_counterexample_scenes: int = 0


_SCOPE = "skill = ? AND context = ? AND event = ? AND key = ? AND rule_scope = ?"
_EPISODE_FIELDS = (
    "id, scene, split, skill, context, event, key, "
    "before_error, tolerance, executed, outcome, before_sample, after_sample, rule_scope"
)
_MIN_SCENES = 2


class ExperienceStore:
    def __init__(self, path: str | Path):
        self._db = sqlite3.connect(path, timeout=10)
        try:
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS episodes (
                    seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL,
                    scene TEXT NOT NULL, split TEXT NOT NULL,
                    skill TEXT NOT NULL, context TEXT NOT NULL,
                    event TEXT NOT NULL, key TEXT NOT NULL,
                    before_error REAL NOT NULL, tolerance REAL NOT NULL,
                    executed INTEGER NOT NULL, outcome TEXT NOT NULL,
                    before_sample TEXT NOT NULL, after_sample TEXT NOT NULL,
                    rule_scope TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS episodes_scope
                    ON episodes(skill, context, event, key, split, scene);
                CREATE INDEX IF NOT EXISTS episodes_scene ON episodes(scene);
                CREATE INDEX IF NOT EXISTS episodes_sources
                    ON episodes(before_sample, after_sample) WHERE before_sample <> '';
                CREATE TABLE IF NOT EXISTS rule_versions (
                    version INTEGER PRIMARY KEY, skill TEXT NOT NULL,
                    context TEXT NOT NULL, event TEXT NOT NULL, key TEXT NOT NULL,
                    action TEXT NOT NULL CHECK(action IN ('promote', 'rollback')),
                    evidence_through INTEGER NOT NULL, reason TEXT NOT NULL,
                    rule_scope TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS rule_scope
                    ON rule_versions(skill, context, event, key, version);
            """)
            # Old rows keep an unversioned scope. Never assign them to a current skill.
            with self.batch():
                for table in ("episodes", "rule_versions"):
                    columns = self._db.execute(f"PRAGMA table_info({table})").fetchall()
                    if "rule_scope" not in {column[1] for column in columns}:
                        self._db.execute(f"ALTER TABLE {table} ADD COLUMN rule_scope TEXT NOT NULL DEFAULT ''")
        except sqlite3.Error:
            self._db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._db.close()

    @contextmanager
    def batch(self):
        """Commit all records for one trace together. Nested records share the transaction."""
        if self._db.in_transaction:
            yield
            return
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            yield

    def record(self, episode: Episode) -> None:
        """Replay is idempotent. Conflicting IDs or scene splits are rejected."""
        labels = (episode.id, episode.scene, episode.skill, episode.context,
                  episode.event, episode.key, episode.outcome)
        if any(not isinstance(item, str) or not item.strip() for item in labels):
            raise ValueError("episode identifiers and outcome must be nonempty strings")
        if episode.split not in ("train", "holdout"):
            raise ValueError("split must be train or holdout")
        if type(episode.executed) is not bool:
            raise ValueError("executed must be a bool")
        if not episode.executed and episode.outcome != "unknown":
            raise ValueError("outcome of an unexecuted action must be unknown")
        sample_ids = (episode.before_sample, episode.after_sample)
        if any(not isinstance(item, str) or (item and not item.strip()) for item in sample_ids):
            raise ValueError("sample IDs must be strings")
        if bool(sample_ids[0]) != bool(sample_ids[1]):
            raise ValueError("provide both sample IDs together")
        if sample_ids[0] and sample_ids[0] == sample_ids[1]:
            raise ValueError("before and after sample IDs must be distinct")
        for value in (episode.before_error, episode.tolerance):
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError("error and tolerance must be finite nonnegative numbers")

        values = astuple(episode)
        with self.batch():
            prior = self._db.execute(
                f"SELECT {_EPISODE_FIELDS} FROM episodes WHERE id = ?", (episode.id,)
            ).fetchone()
            if prior is not None:
                if prior != values:
                    raise ValueError("episode ID already exists with different evidence")
                return
            other = self._db.execute(
                "SELECT split FROM episodes WHERE scene = ? LIMIT 1", (episode.scene,)
            ).fetchone()
            if other is not None and other[0] != episode.split:
                raise ValueError("the same scene cannot occur in both splits")
            if episode.before_sample:
                reused = self._db.execute(
                    """SELECT 1 FROM episodes
                       WHERE scene <> ? AND
                       (before_sample IN (?, ?) OR after_sample IN (?, ?))
                       LIMIT 1""", (episode.scene, *sample_ids, *sample_ids)
                ).fetchone()
                if reused:
                    raise ValueError("the same sample cannot belong to different scenes")
            self._db.execute(
                f"INSERT INTO episodes ({_EPISODE_FIELDS}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", values
            )

    def review(self, candidate: Candidate) -> Review:
        rows = self._db.execute(
            f"""SELECT split, scene, MIN(before_error > tolerance),
                       MIN(before_sample <> '' AND after_sample <> '')
                FROM episodes WHERE {_SCOPE}
                GROUP BY split, scene ORDER BY split, scene""", astuple(candidate)
        )
        counts = {"train": 0, "holdout": 0}
        for split, scene, supports, has_provenance in rows:
            if not has_provenance:
                return Review(False, f"missing sample provenance in {split} scene {scene}")
            if not supports:
                return Review(False, f"counterexample in {split} scene {scene}")
            counts[split] += 1
        reason = f"{counts['train']} train and {counts['holdout']} holdout scenes"
        if min(counts.values()) < _MIN_SCENES:
            return Review(False, f"insufficient evidence: {reason}; need 2 of each")
        return Review(True, f"all measurements exceed tolerance across {reason}")

    def _latest_action(self, candidate: Candidate) -> str | None:
        row = self._db.execute(
            f"SELECT action FROM rule_versions WHERE {_SCOPE} ORDER BY version DESC LIMIT 1",
            astuple(candidate),
        ).fetchone()
        return row[0] if row else None

    def _append_version(self, candidate: Candidate, action: str, reason: str) -> None:
        self._db.execute(
            """INSERT INTO rule_versions
               (skill, context, event, key, rule_scope, action, reason, evidence_through)
               VALUES (?, ?, ?, ?, ?, ?, ?, (SELECT COALESCE(MAX(seq), 0) FROM episodes))""",
            (*astuple(candidate), action, reason),
        )

    def promote(self, candidate: Candidate) -> Review:
        with self.batch():
            review = self.review(candidate)
            if review.accepted and self._latest_action(candidate) != "promote":
                self._append_version(candidate, "promote", review.reason)
            return review

    def active_rules(self, skill: str, context: str, event: str, rule_scope: str = "") -> tuple[str, ...]:
        rows = self._db.execute(
            """SELECT key FROM rule_versions
               WHERE action = 'promote' AND version IN (
                   SELECT MAX(version) FROM rule_versions
                   WHERE skill = ? AND context = ? AND event = ? AND rule_scope = ? GROUP BY key
               ) ORDER BY key""", (skill, context, event, rule_scope)
        )
        return tuple(row[0] for row in rows)

    def status(self, candidate: Candidate) -> RuleStatus:
        """Report later contrary observations without silently changing a live rule."""
        row = self._db.execute(
            f"SELECT action, evidence_through FROM rule_versions WHERE {_SCOPE} ORDER BY version DESC LIMIT 1",
            astuple(candidate),
        ).fetchone()
        active = bool(row and row[0] == "promote")
        counterexamples = scenes = contrary_scenes = 0
        if active:
            counterexamples, scenes, contrary_scenes = self._db.execute(
                f"""SELECT COUNT(CASE WHEN before_error <= tolerance THEN 1 END),
                           COUNT(DISTINCT scene),
                           COUNT(DISTINCT CASE WHEN before_error <= tolerance THEN scene END)
                    FROM episodes WHERE {_SCOPE} AND seq > ?""", (*astuple(candidate), row[1])
            ).fetchone()
        return RuleStatus(active, self.review(candidate), counterexamples, scenes, contrary_scenes)

    def rollback(self, skill: str, context: str, event: str, key: str, rule_scope: str = "") -> bool:
        candidate = Candidate(skill, context, event, key, rule_scope)
        with self.batch():
            if self._latest_action(candidate) != "promote":
                return False
            self._append_version(candidate, "rollback", "explicit rollback")
            return True
