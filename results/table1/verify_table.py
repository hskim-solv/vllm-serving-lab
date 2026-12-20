"""Check the published sweep against aggregate JSON. No GPU or API needed.

Request and token throughput are recomputed. TTFT percentiles can only be
cross-checked against the stored summaries: latencies are not raw TTFT samples.
"""
import json
import math
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "20261218-1048"


def check(row):
    concurrency, count, p50, p95, p99, tpot, tokens, requests = row
    run = json.loads((SOURCE / f"c{int(concurrency)}.json").read_text(encoding="utf-8"))
    n = run["completed"]
    if (run["max_concurrency"], n, run["failed"], run["num_prompts"]) != (
        concurrency, count, 0, count
    ):
        raise ValueError(f"Counts do not match for concurrency {concurrency}")
    measured = [run[k] for k in ("p50_ttft_ms", "p95_ttft_ms", "p99_ttft_ms",
                                "p50_tpot_ms")]
    rate = run["total_output_tokens"] / run["duration"]
    measured.extend([rate, n / run["duration"]])
    if not all(math.isclose(x, y, rel_tol=0, abs_tol=0.050001)
               for x, y in zip(measured, [p50, p95, p99, tpot, tokens, requests])):
        raise ValueError(f"Table mismatch at {concurrency}: {measured}")
    print(f"c={concurrency:g} n={n} output={rate:.1f} tok/s TTFT p95={p95:.1f} ms")
    return rate, measured[1]


if __name__ == "__main__":
    lines = (SOURCE / "table1.md").read_text(encoding="utf-8").splitlines()
    rows = [[float(x.strip().replace(",", "")) for x in line.strip("|").split("|")]
            for line in lines if line.startswith("| ") and line[2].isdigit()]
    if [r[0] for r in rows] != [1, 4, 16, 64]:
        raise ValueError("Expected four rows for 1, 4, 16, 64")
    results = [check(row) for row in rows]
    rate16, delay16 = results[2]
    rate64, delay64 = results[3]
    print(f"64 vs 16: throughput x{rate64/rate16:.2f}, p95 TTFT x{delay64/delay16:.2f}")
