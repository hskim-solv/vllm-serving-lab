"""Synthetic v0.35.0-shaped data, fixed independently of the auditing module."""

import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import crossover  # noqa: E402

RUNS = [16, 64, 64, 16, 16, 64, 64, 16]
WARM = """Synthetic console
Warming up with 16 requests...
Warmup run completed.
Starting main benchmark run...
"""


def fixtures(folder):
    study = dict(
        kind="synthetic",
        device="fixture only",
        driver="none",
        model_revision="fixture",
        engine_version="0.35.0",
        server_command="none",
        hourly_usd=0.0,
        billable_seconds=3600,
        other_usd=0.0,
    )
    (folder / "study.json").write_text(json.dumps(study))
    for i, level in enumerate(RUNS):
        n = f"t{i + 1:02d}-c{level}"
        failed = int(i == 1)
        successes = 1000 - failed
        # 950 low + 50 high TTFTs yields a linearly interpolated p95 of 105ms.
        # Remove a high sample as a timeout in trial two. It must not enter p95.
        raw = dict(
            model_id="Qwen/Qwen2.5-7B-Instruct-AWQ",
            num_prompts=1000,
            request_rate="inf",
            protocol="paired-v1",
            trial=n,
            warmups="16",
            trial_seed="0",
            target_input="512",
            target_output="128",
            date=f"20200101-00{i * 6:02d}00",
            max_concurrency=level,
            duration=300,
            failed=failed,
            completed=successes,
            total_input_tokens=512 * successes,
            total_output_tokens=128 * successes,
            output_throughput=128 * successes / 300,
            input_lens=[512] * 1000,
            output_lens=[128] * successes + [0] * failed,
            ttfts=[0.1] * 950 + [0.2] * (50 - failed) + [9.0] * failed,
            errors=[""] * successes + ["timeout"] * failed,
            p95_ttft_ms=100 if failed else 105,
        )
        (folder / f"{n}.json").write_text(json.dumps(raw))
        (folder / f"{n}.txt").write_text(WARM)


class StudyAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        fixtures(self.folder)
        self.first = self.folder / "t01-c16.json"

    def test_crossed_order_and_cli(self):
        plan = list(crossover.commands())
        self.assertEqual(len(plan), 8)
        for i, cmd in enumerate(plan):
            args = shlex.split(cmd)
            for name, value in [
                ("--max-concurrency", RUNS[i]),
                ("--num-prompts", 1000),
                ("--num-warmups", 16),
                ("--random-input-len", 512),
                ("--random-output-len", 128),
                ("--random-range-ratio", 0),
                ("--seed", 0),
            ]:
                self.assertEqual(args[args.index(name) + 1], str(value))
            self.assertIn("--save-detailed", args)
            self.assertIn("--ignore-eos", args)

    def test_interpolation_failures_and_cost(self):
        data = crossover.audit(self.folder)
        self.assertAlmostEqual(data["trials"][0]["ttft_p95_ms"], 105)
        self.assertAlmostEqual(data["trials"][1]["ttft_p95_ms"], 100)
        self.assertEqual(data["groups"][64]["failure_rate"], 1 / 4000)
        self.assertEqual(data["groups"][16]["failure_rate"], 0)
        self.assertEqual(data["kind"], "synthetic")
        self.assertEqual(data["calculated_cost_usd"], 0)
        path = self.folder / "study.json"
        study = json.loads(path.read_text())
        study.update(hourly_usd=0.6, other_usd=0.25)
        path.write_text(json.dumps(study))
        self.assertAlmostEqual(
            crossover.audit(self.folder)["calculated_cost_usd"], 0.85
        )

    def test_missing_billing_interval(self):
        path = self.folder / "study.json"
        original = json.loads(path.read_text())
        for bad in [2400, 359, -1, None, False]:
            with self.subTest(seconds=bad):
                path.write_text(json.dumps({**original, "billable_seconds": bad}))
                with self.assertRaisesRegex(ValueError, "billable|cost"):
                    crossover.audit(self.folder)

    def test_duplicate_fields_cannot_hide_a_different_request_count_or_price(self):
        for path, field in [
            (self.first, "num_prompts"),
            (self.folder / "study.json", "hourly_usd"),
        ]:
            with self.subTest(field=field):
                original = path.read_text()
                try:
                    path.write_text('{"' + field + '":999,' + original[1:])
                    with self.assertRaisesRegex(ValueError, "duplicate"):
                        crossover.audit(self.folder)
                finally:
                    path.write_text(original)

    def test_calculated_cost_must_be_finite(self):
        path = self.folder / "study.json"
        study = json.loads(path.read_text())
        study.update(hourly_usd=1e308, billable_seconds=7200)
        path.write_text(json.dumps(study))
        with self.assertRaisesRegex(ValueError, "cost"):
            crossover.audit(self.folder)

    def test_success_latency_cannot_exceed_trial_even_if_p95_matches(self):
        raw = json.loads(self.first.read_text())
        raw["ttfts"][-1] = raw["duration"] + 1
        self.assertAlmostEqual(crossover.p95(raw["ttfts"]), raw["p95_ttft_ms"])
        self.first.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError, "TTFT exceeds"):
            crossover.audit(self.folder)

    def test_invalid_record_shape_and_unrepresentable_units(self):
        path = self.folder / "study.json"
        study = json.loads(path.read_text())
        for invalid in [[], None, {**study, "hourly_usd": 10**420}]:
            with self.subTest(kind=type(invalid)):
                path.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError, "object|cost"):
                    crossover.audit(self.folder)

    def test_detect_drift_and_bad_counts(self):
        first = json.loads(self.first.read_text())
        for key, bad in [
            ("num_prompts", 64),
            ("trial_seed", "1"),
            ("model_id", "other"),
            ("max_concurrency", 64),
            ("warmups", "8"),
            ("duration", 0),
            ("failed", 1),
            ("total_output_tokens", 999),
            ("p95_ttft_ms", 100),
            ("output_throughput", float("nan")),
            ("ttfts", []),
            ("completed", True),
            ("errors", [""] * 999),
        ]:
            with self.subTest(key=key):
                self.first.write_text(json.dumps({**first, key: bad}))
                with self.assertRaisesRegex(ValueError, key):
                    crossover.audit(self.folder)

    def test_reject_duplicated_or_nonchronological_material(self):
        other = self.folder / "t02-c64.json"
        raw = json.loads(other.read_text())
        raw["date"] = "20200101-000001"
        other.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            crossover.audit(self.folder)
        other.unlink()
        with self.assertRaisesRegex(ValueError, "trial files"):
            crossover.audit(self.folder)

    def test_warmup_not_present_or_retried(self):
        for content in ["", WARM + WARM, WARM + "retrying without cache_salt"]:
            self.first.with_suffix(".txt").write_text(content)
            with self.assertRaisesRegex(ValueError, "warmup"):
                crossover.audit(self.folder)

    def test_partial_or_unknown_samples(self):
        original = json.loads(self.first.read_text())
        for key, value in [
            ("ttfts", -0.2),
            ("input_lens", 511),
            ("output_lens", 127),
            ("errors", "server error"),
        ]:
            with self.subTest(key=key):
                raw = original.copy()
                raw[key] = [value] + original[key][1:]
                self.first.write_text(json.dumps(raw))
                with self.assertRaisesRegex(ValueError, "record|lengths|ambiguous"):
                    crossover.audit(self.folder)

    def test_wholly_failed_trial_has_no_p95(self):
        first = json.loads(self.first.read_text())
        first.update(
            completed=0,
            failed=1000,
            total_input_tokens=0,
            total_output_tokens=0,
            ttfts=[0.0] * 1000,
            output_lens=[0] * 1000,
            errors=["timeout"] * 1000,
            p95_ttft_ms=0,
            output_throughput=0,
        )
        self.first.write_text(json.dumps(first))
        result = crossover.audit(self.folder)
        self.assertIsNone(result["groups"][16]["median_of_run_p95_ms"])
        self.assertIsNone(result["trials"][0]["ttft_p95_ms"])
        self.assertEqual(result["groups"][16]["failure_rate"], 0.25)


if __name__ == "__main__":
    unittest.main()
