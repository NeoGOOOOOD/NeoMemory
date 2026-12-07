import unittest

from robot_memory.control import Segment, Supervisor
from robot_memory.evidence import Observation, Requirement, WorkingMemory


class RecordingDriver:
    def __init__(self):
        self.calls = []
        self.fail_start = False
        self.fail_stop = False

    def start(self, subject, segment):
        self.calls.append(("start", subject, segment.name))
        if self.fail_start:
            raise OSError("lost start acknowledgement")

    def stop(self, subject, segment, exit_action):
        self.calls.append(("stop", subject, segment.name, exit_action))
        if self.fail_stop:
            raise OSError("drive unavailable")


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.memory = WorkingMemory()
        self.driver = RecordingDriver()
        self.supervisor = Supervisor(self.memory, self.driver)
        self.segment = Segment("lower", (Requirement("pose", 2.0),), 1.0, "hold")

    def pose(self, at=0.0, value=True):
        self.memory.observe(Observation("cart", "pose", value, at, at, "camera", f"image-{at}"))

    def start(self, now=0.0):
        return self.supervisor.begin("cart", self.segment, now)

    def test_requires_evidence_covering_motion_budget(self):
        self.assertEqual(self.start().status, "blocked")
        self.pose()
        self.assertEqual(self.start(1.5).status, "blocked")
        self.assertEqual(self.driver.calls, [])

    def test_duplicate_requests_do_not_start_another_segment(self):
        self.pose()
        self.assertEqual(self.start().status, "running")
        self.assertIs(self.supervisor.active, self.segment)
        self.assertEqual(self.start().status, "busy")
        self.assertEqual(self.supervisor.tick(0.75).status, "running")
        self.assertEqual(self.supervisor.finish(1.0).status, "finished")
        self.assertIsNone(self.supervisor.active)
        self.assertEqual(self.supervisor.finish(1.0).status, "idle")
        self.assertEqual(self.driver.calls, [("start", "cart", "lower")])

    def test_invalidation_and_duplicate_request_cannot_restart_segment(self):
        self.pose()
        self.start()
        self.memory.invalidate("cart", "pose", 0.5)
        self.assertEqual(self.start(0.5).status, "stopped")
        self.assertEqual(self.driver.calls[-1], ("stop", "cart", "lower", "hold"))
        self.pose(0.75)
        self.assertEqual(self.supervisor.tick(0.75).status, "idle")
        self.assertEqual(len(self.driver.calls), 2)
        self.assertFalse(self.supervisor.faulted)

    def test_checkpoint_acknowledgement_still_rechecks_evidence(self):
        self.pose()
        self.start()
        self.pose(0.5, False)
        self.assertEqual(self.supervisor.finish(0.5).status, "stopped")
        self.assertEqual(self.driver.calls[-1], ("stop", "cart", "lower", "hold"))

    def test_deadline_tick_or_late_acknowledgement_invokes_exit(self):
        for operation, timestamp in (("tick", 1.0), ("finish", 1.01)):
            with self.subTest(operation=operation):
                driver = RecordingDriver()
                supervisor = Supervisor(self.memory, driver)
                self.pose()
                supervisor.begin("cart", self.segment, 0.0)
                self.assertEqual(getattr(supervisor, operation)(timestamp).status, "stopped")
                self.assertEqual(driver.calls[-1][-1], "hold")
                self.assertEqual(supervisor.tick(timestamp).status, "idle")

    def test_tick_uses_remaining_horizon_and_never_extends_deadline(self):
        self.pose()
        self.assertEqual(self.start(1.0).status, "running")
        self.assertEqual(self.supervisor.tick(1.75).status, "running")
        self.pose(1.75)
        self.assertEqual(self.supervisor.tick(2.0).status, "stopped")

    def measurement(self, captured, x, source="camera", received=None):
        received = captured if received is None else received
        self.memory.observe(Observation("cart", "pose", True, captured, received, source,
                                        f"{source}/{captured}", x))

    def numeric_start(self, at):
        self.segment = Segment("lower", (Requirement("pose", 2.0, max_drift=0.02),), 1.0, "hold")
        self.assertEqual(self.start(at).status, "running")

    def test_many_small_updates_compare_against_the_dispatched_target(self):
        self.measurement(0.0, 0.42)
        self.numeric_start(0.0)
        for t, x in ((0.25, 0.43), (0.5, 0.438)):
            self.measurement(t, x)
            self.assertEqual(self.supervisor.tick(t).status, "running")
        self.measurement(0.75, 0.446)
        self.assertEqual(self.supervisor.tick(0.75).status, "stopped")
        self.assertEqual(self.driver.calls[-1], ("stop", "cart", "lower", "hold"))

    def test_late_but_current_measurement_can_veto_remaining_motion(self):
        self.measurement(1.0, 0.0)
        self.numeric_start(1.125)
        self.measurement(1.25, 0.015)
        self.assertEqual(self.supervisor.tick(1.25).status, "running")
        # Covers the present but expires before 2.125. Agrees with the other
        # current reading within tolerance while disagreeing with the command.
        self.measurement(0.0, 0.03, source="depth", received=1.375)
        self.assertEqual(self.supervisor.tick(1.375).status, "stopped")

    def test_numeric_drift_checked_on_driver_checkpoint(self):
        self.measurement(0.0, 0.42)
        self.numeric_start(0.0)
        self.measurement(0.5, 0.48)
        self.assertEqual(self.supervisor.finish(0.5).status, "stopped")

    def test_tied_timestamps_use_the_same_target_as_dispatch(self):
        self.measurement(0.0, 0.40, source="alpha")
        self.measurement(0.0, 0.415, source="zeta")
        self.numeric_start(0.0)
        for source in ("alpha", "zeta"):
            self.measurement(0.25, 0.43, source=source)
        # Within tolerance of the deterministically selected zeta sample.
        self.assertEqual(self.supervisor.finish(0.25).status, "finished")

    def test_failed_start_requests_exit_and_latches(self):
        self.pose()
        self.driver.fail_start = True
        self.assertEqual(self.start().status, "fault")
        self.assertEqual(self.driver.calls[-1][-1], "hold")
        self.assertTrue(self.supervisor.faulted)
        self.assertIsNone(self.supervisor.active)
        self.assertEqual(self.start().status, "fault")
        self.assertEqual(len(self.driver.calls), 2)

    def test_failed_exit_preserves_uncertain_motion_and_latches(self):
        self.pose()
        self.start()
        self.driver.fail_stop = True
        self.assertEqual(self.supervisor.tick(1.0).status, "fault")
        self.assertIs(self.supervisor.active, self.segment)
        self.assertTrue(self.supervisor.faulted)
        self.assertEqual(self.start(1.0).status, "fault")
        self.assertEqual(len(self.driver.calls), 2)

    def test_bad_clock_during_motion_exits_before_rejecting_timestamp(self):
        self.pose()
        self.start(1.0)
        with self.assertRaises(ValueError):
            self.supervisor.tick(0.9)
        self.assertTrue(self.supervisor.faulted)
        self.assertEqual(self.driver.calls[-1][-1], "hold")

    def test_rejects_nan_infinite_and_zero_duration_inputs(self):
        for bad_horizon in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(bad_horizon=bad_horizon), self.assertRaises(ValueError):
                Segment("lower", (), bad_horizon, "hold")
        with self.assertRaises(ValueError):
            self.start(float("nan"))
        self.assertEqual(self.driver.calls, [])


if __name__ == "__main__":
    unittest.main()
