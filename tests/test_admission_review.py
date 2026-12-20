"""Fault injection against a live loopback trace. No external model required."""

import asyncio
from copy import deepcopy
import unittest

from scripts.admission_fixture import Gate
from scripts.admission_review import exercise, validate


class AdmissionTraceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = asyncio.run(asyncio.wait_for(exercise(), 10))

    def setUp(self):
        self.raw = deepcopy(self.trace)

    def event(self, key, step):
        return next(
            e for e in self.raw["events"] if (e["id"], e["event"]) == (key, step)
        )

    def test_loopback(self):
        result = validate(self.raw)
        self.assertEqual(result["requests"], 13)
        self.assertEqual(result["success_samples"], 8)
        self.assertEqual(result["non_success"], 5)
        self.assertEqual(
            result["outcomes"],
            dict(complete=8, cancelled=2, rejected=1, timeout=1, truncated=1),
        )
        self.assertEqual((result["peak_live"], result["peak_waiting"]), (1, 1))
        self.assertEqual(result["residual"], [0, 0])

    def test_partial_stream_is_not_a_sample(self):
        control = self.raw["eof_comparison"]
        self.assertIs(control["full_ok"], True)
        self.assertIs(control["loadgen_ok"], False)
        self.assertEqual(control["loadgen_error"], "incomplete stream")
        self.assertEqual(control["partial_tokens"], 0)
        next(c for c in self.raw["client"] if c["id"] == "truncated")["done"] = True
        with self.assertRaisesRegex(ValueError, "client result"):
            validate(self.raw)

    def test_missing_eof_control(self):
        del self.raw["eof_comparison"]["loadgen_ok"]
        with self.assertRaisesRegex(ValueError, "EOF control"):
            validate(self.raw)

    def test_gauge(self):
        self.event("pending", "queued")["active"] = 0
        with self.assertRaisesRegex(ValueError, "gauge"):
            validate(self.raw)

    def test_duplicate_client(self):
        self.raw["client"][2]["id"] = self.raw["client"][0]["id"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate(self.raw)

    def test_missing_stage(self):
        for key, step, reason in [
            ("initial-success", "released", "lifecycle"),
            ("pending", "queued", "gauge mismatch"),
            ("cancel-waiter", "dequeued", "lifecycle"),
            ("truncated", "closed", "incomplete trace"),
        ]:
            with self.subTest(step=step):
                self.raw = deepcopy(self.trace)
                self.raw["events"].remove(self.event(key, step))
                with self.assertRaisesRegex(ValueError, reason):
                    validate(self.raw)

    def test_terminal_before_first(self):
        first = self.event("truncated", "first")
        end = self.event("truncated", "truncated")
        first["event"], end["event"] = end["event"], first["event"]
        with self.assertRaisesRegex(ValueError, "lifecycle"):
            validate(self.raw)

    def test_early_timeout(self):
        key = "first-token-timeout"
        self.event(key, "timeout")["at_ms"] = self.event(key, "acquired")["at_ms"]
        with self.assertRaisesRegex(ValueError, "too early"):
            validate(self.raw)

    def test_invalid_latency(self):
        self.raw["client"][0]["first_ms"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid token"):
            validate(self.raw)

    def test_config_drift(self):
        self.raw["config"]["queue_limit"] += 1
        with self.assertRaisesRegex(ValueError, "drift"):
            validate(self.raw)


class GateTest(unittest.IsolatedAsyncioTestCase):
    async def test_duplicate_reservations_preserve_ownership(self):
        gate = Gate(1, 1)
        gate.enter("holder")
        waiting = gate.enter("waiting")
        for key in ("holder", "waiting"):
            with self.assertRaisesRegex(ValueError, "duplicate reservation"):
                gate.enter(key)
        gate.leave("holder")
        self.assertTrue(waiting.is_set())
        gate.leave("waiting")
        self.assertFalse(gate.live or gate.queue)

    async def test_promotion_reserves_before_wakeup(self):
        gate = Gate(1, 2)
        self.assertTrue(gate.enter("holder").is_set())
        first = gate.enter("first")
        second = gate.enter("second")
        self.assertIsNone(gate.enter("excess"))
        gate.leave("holder")
        self.assertTrue(first.is_set())
        self.assertFalse(second.is_set())
        self.assertEqual(gate.live, {"first"})
        # A disconnect between promotion and resumption must also free a slot.
        gate.leave("first")
        self.assertTrue(second.is_set())
        self.assertEqual(gate.live, {"second"})
        gate.leave("second")
        self.assertFalse(gate.live or gate.queue)

    async def test_queued_withdrawal_keeps_fifo(self):
        gate = Gate(1, 2)
        gate.enter("holder")
        removed = gate.enter("removed")
        next_waiter = gate.enter("next")
        gate.leave("removed")
        gate.leave("holder")
        self.assertFalse(removed.is_set())
        self.assertTrue(next_waiter.is_set())
        gate.leave("next")
        self.assertFalse(gate.live or gate.queue)


if __name__ == "__main__":
    unittest.main()
