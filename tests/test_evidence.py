import math
import unittest

from robot_memory.evidence import Observation, Requirement, WorkingMemory


def reading(source="camera", sample="frame-1", value=True, capture=10.0,
            receipt=None, subject="cart-7", key="opening_aligned"):
    return Observation(subject, key, value, capture,
                       capture if receipt is None else receipt, source, sample)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.wm = WorkingMemory()
        self.req = Requirement("opening_aligned", max_age=2)

    def state(self, now=10, horizon=0, requirement=None):
        return self.wm.assess("cart-7", requirement or self.req, now, horizon).state

    def test_delay_freshness_and_horizon(self):
        self.wm.observe(reading(receipt=11))
        self.assertEqual(self.state(now=9), "unknown")
        self.assertEqual(self.state(now=10.9), "unknown")
        self.assertEqual(self.state(now=11, horizon=1), "supported")
        self.assertEqual(self.state(now=11, horizon=1.001), "unknown")
        self.assertEqual(self.state(now=12.001), "unknown")

    def test_explicit_invalidation_rejects_equal_capture_even_if_delayed(self):
        self.wm.observe(reading(key="identified"))
        self.wm.observe(reading(subject="cart-8"))
        self.wm.invalidate("cart-7", self.req.key, 10)
        self.wm.invalidate("cart-7", self.req.key, 9)
        self.wm.observe(reading(receipt=10.2))
        self.assertEqual(self.state(now=10.2), "unknown")
        self.assertEqual(self.wm.assess("cart-8", self.req, 10.2).state, "supported")
        self.assertEqual(self.state(now=10.2, requirement=Requirement("identified", 2)),
                         "supported")
        self.wm.observe(reading(capture=10.1, receipt=10.3, sample="frame-2"))
        self.assertEqual(self.state(now=10.3), "supported")

    def test_late_events_cannot_rewind_a_sensor(self):
        self.wm.observe(reading(capture=11, value=False, sample="frame-2"))
        self.wm.observe(reading(receipt=11.5))
        self.wm.invalidate("cart-7", self.req.key, 10.5)
        self.assertEqual(self.state(now=11.5), "refuted")

    def test_shared_origin_and_echoes_never_satisfy_quorum(self):
        req = Requirement(self.req.key, 2, 2)
        self.wm.observe(reading())
        self.wm.observe(reading(receipt=10.1))
        self.wm.observe(reading(source="alias"))
        self.assertEqual(self.state(now=10.1, requirement=req), "unknown")
        self.wm.observe(reading(sample="frame-2", capture=10.1, source="alias"))
        self.assertEqual(self.state(now=10.1, requirement=req), "unknown")
        self.wm.observe(reading(sample="laser-1", capture=10.1, source="laser"))
        self.assertEqual(self.state(now=10.1, requirement=req), "supported")

    def test_future_receipt_cannot_hide_a_previously_visible_negative(self):
        self.wm.observe(reading())
        self.wm.observe(reading(source="laser", sample="laser-1", value=False))
        self.wm.observe(reading(source="laser", sample="laser-2", capture=10.2, receipt=11))
        self.assertEqual(self.state(now=10.5), "unknown")
        self.assertEqual(self.state(now=11), "supported")

    def test_retimestamped_retained_sample_blocks_even_after_event(self):
        self.wm.observe(reading())
        self.wm.invalidate("cart-7", self.req.key, 10)
        self.wm.observe(reading(source="laser", sample="laser-1", capture=10.3))
        with self.assertRaises(ValueError):
            self.wm.observe(reading(capture=10.4))
        self.assertEqual(self.state(now=10.5), "unknown")
        self.wm.invalidate("cart-7", self.req.key, 10.3)
        self.assertEqual(self.state(now=10.5), "unknown")
        self.wm.invalidate("cart-7", self.req.key, 10.4)
        self.wm.observe(reading(capture=10.6, sample="frame-2"))
        self.assertEqual(self.state(now=10.6), "supported")

    def test_one_source_cannot_supply_two_votes(self):
        self.wm.observe(reading())
        self.wm.observe(reading(sample="frame-2", capture=10.1))
        self.assertEqual(self.state(now=10.1, requirement=Requirement(self.req.key, 2, 2)),
                         "unknown")

    def test_same_source_numeric_ties_are_checked_in_both_orders(self):
        req = Requirement("pose", 1, max_drift=0.02)
        for x, y in ((0.42, 0.82), (0.42, 0.43)):
            targets = []
            samples = (Observation("cart", "pose", True, 1, 1, "camera", "a", x),
                       Observation("cart", "pose", True, 1, 1, "camera", "b", y))
            for order in (samples, samples[::-1]):
                wm = WorkingMemory()
                for sample in order:
                    wm.observe(sample)
                result = wm.assess("cart", req, 1)
                if y == 0.82:
                    self.assertEqual(result.state, "conflict")
                else:
                    targets.append(result.target())
                    self.assertEqual(wm.assess("cart", Requirement("pose", 1, 2), 1).state, "unknown")
                wm.observe(Observation("cart", "pose", True, 1.1, 1.1, "camera", "c", 0.44))
                self.assertEqual(wm.assess("cart", req, 1.1).target(), 0.44)
            if targets:
                self.assertEqual(targets[0], targets[1])

    def test_duplicate_preserves_earliest_receipt(self):
        self.wm.observe(reading(receipt=10.1))
        self.wm.observe(reading(receipt=10.2))
        evidence = self.wm.assess("cart-7", self.req, 10.15).evidence
        self.assertEqual([obs.received_at for obs in evidence], [10.1])

    def test_negative_valid_now_still_vetoes_despite_shorter_lifetime(self):
        self.wm.observe(reading(source="laser", capture=9, value=False, sample="laser-1"))
        self.wm.observe(reading())
        self.assertEqual(self.state(now=10.9, horizon=1.1), "conflict")
        self.assertEqual(self.state(now=11.1, horizon=0.1), "supported")

    def test_ties_preserve_both_polarities_independent_of_arrival_order(self):
        for values in [(True, False), (False, True)]:
            self.wm = WorkingMemory()
            for value in values:
                self.wm.observe(reading(value=value))
            self.assertEqual(self.state(), "conflict")

    def test_capacity_overflow_fails_closed_until_event_revalidation(self):
        self.wm = WorkingMemory(max_conditions=1, max_sources_per_condition=1)
        self.wm.observe(reading())
        with self.assertRaises(OverflowError):
            self.wm.observe(reading(value=False, source="laser", sample="laser-1"))
        self.assertEqual(self.state(), "unknown")
        with self.assertRaises(OverflowError):
            self.wm.observe(reading(subject="cart-8"))
        self.wm.invalidate("cart-7", self.req.key, 10)
        self.wm.observe(reading(capture=11, sample="frame-2"))
        self.assertEqual(self.state(now=11), "supported")

    def test_partial_invalidation_after_overflow_cannot_clear_a_later_veto(self):
        self.wm = WorkingMemory(max_sources_per_condition=1)
        self.wm.observe(reading())
        for stamp in [11, 10.5]:
            with self.assertRaises(OverflowError):
                self.wm.observe(reading(source="laser", sample=str(stamp),
                                        value=False, capture=stamp))
        self.wm.invalidate("cart-7", self.req.key, 10.7)
        self.wm.observe(reading(sample="frame-2", capture=11))
        self.assertEqual(self.state(now=11), "unknown")
        self.wm.invalidate("cart-7", self.req.key, 11)
        self.assertEqual(self.state(now=11), "unknown")

    def test_invalid_inputs_never_become_evidence(self):
        for value in (math.nan, math.inf, -math.inf, True):
            with self.assertRaises(ValueError):
                reading(capture=value)
            with self.assertRaises(ValueError):
                reading(receipt=value)
            with self.assertRaises(ValueError):
                self.state(now=value)
            with self.assertRaises(ValueError):
                self.state(horizon=value)
            with self.assertRaises(ValueError):
                self.wm.invalidate("cart-7", self.req.key, at=value)
            with self.assertRaises(ValueError):
                Requirement(self.req.key, max_age=value)
        for operation in (lambda: reading(receipt=9), lambda: reading(value=1),
                          lambda: reading(source=" "), lambda: self.state(horizon=-1),
                          lambda: Requirement("k", -1), lambda: Requirement("k", 1, 0)):
            with self.assertRaises(ValueError):
                operation()


if __name__ == "__main__":
    unittest.main()
