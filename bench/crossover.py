"""Offline design and audit of a paired vLLM benchmark. Never starts a workload."""

import argparse
import json
import math
import shlex
from datetime import datetime
from pathlib import Path
from statistics import median

MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
N, INPUT, OUTPUT, WARMUP = 1000, 512, 128, 16
ORDER = (16, 64, 64, 16, 16, 64, 64, 16)
METADATA = dict(
    protocol="paired-v1",
    warmups=str(WARMUP),
    trial_seed="0",
    target_input=str(INPUT),
    target_output=str(OUTPUT),
)


def trial_id(index):
    return f"t{index + 1:02d}-c{ORDER[index]}"


def commands():
    """Emit text only. An operator must confirm cost controls before any run."""
    for index, concurrency in enumerate(ORDER):
        name = trial_id(index)
        tags = {**METADATA, "trial": name}
        args = [
            "vllm",
            "bench",
            "serve",
            "--model",
            MODEL,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--dataset-name",
            "random",
            "--random-input-len",
            str(INPUT),
            "--random-output-len",
            str(OUTPUT),
            "--random-range-ratio",
            "0",
            "--num-prompts",
            str(N),
            "--max-concurrency",
            str(concurrency),
            "--request-rate",
            "inf",
            "--ignore-eos",
            "--seed",
            "0",
            "--num-warmups",
            str(WARMUP),
            "--percentile-metrics",
            "ttft",
            "--metric-percentiles",
            "95",
            "--save-result",
            "--save-detailed",
            "--result-dir",
            ".",
            "--result-filename",
            name + ".json",
            "--disable-tqdm",
            "--metadata",
            *(f"{k}={v}" for k, v in tags.items()),
        ]
        yield shlex.join(args) + f" > {name}.txt 2>&1"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(x):
    try:
        return type(x) in (int, float) and math.isfinite(x) and x >= 0
    except OverflowError:
        return False


def read_record(path):
    def unique(pairs):
        record = {}
        for key, value in pairs:
            require(key not in record, f"{path.name}: duplicate JSON field")
            record[key] = value
        return record

    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    require(isinstance(data, dict), f"{path.name}: expected JSON object")
    return data


def p95(values):
    """Linear interpolation as in numpy.percentile, in milliseconds."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * 0.95
    lo, hi = math.floor(position), math.ceil(position)
    return 1000 * (ordered[lo] + (position - lo) * (ordered[hi] - ordered[lo]))


def validate_trial(data, log, index):
    name = trial_id(index)
    expected = {
        **METADATA,
        "trial": name,
        "num_prompts": N,
        "model_id": MODEL,
        "max_concurrency": ORDER[index],
        "request_rate": "inf",
    }
    for key, value in expected.items():
        require(
            data.get(key) == value and type(data[key]) is type(value), f"{name}: {key}"
        )
    warm = f"Warming up with {WARMUP} requests..."
    done = "Warmup run completed."
    start = "Starting main benchmark run..."
    require(
        log.count(warm) == log.count(done) == log.count(start) == 1
        and log.index(warm) < log.index(done) < log.index(start)
        and "retrying without cache_salt" not in log,
        f"{name}: warmup",
    )
    for key in ("input_lens", "output_lens", "ttfts", "errors"):
        require(
            isinstance(data.get(key), list) and len(data[key]) == N, f"{name}: {key}"
        )
    ok = []
    for i, (ni, no, ttft, error) in enumerate(
        zip(
            data["input_lens"],
            data["output_lens"],
            data["ttfts"],
            data["errors"],
            strict=True,
        )
    ):
        require(
            isinstance(error, str)
            and type(ni) is int
            and type(no) is int
            and number(ttft),
            f"{name}: malformed record {i}",
        )
        if error:
            require(no == 0 and ni in (0, INPUT), f"{name}: ambiguous failure {i}")
        else:
            require(
                ni == INPUT and no == OUTPUT and ttft > 0,
                f"{name}: lengths or TTFT {i}",
            )
            ok.append(ttft)
    completed, failed = len(ok), N - len(ok)
    for key, expected_count in {
        "completed": completed,
        "failed": failed,
        "total_input_tokens": completed * INPUT,
        "total_output_tokens": completed * OUTPUT,
    }.items():
        require(
            type(data.get(key)) is int and data[key] == expected_count, f"{name}: {key}"
        )
    require(number(data.get("duration")) and data["duration"] > 0, f"{name}: duration")
    require(
        all(value <= data["duration"] for value in ok),
        f"{name}: successful TTFT exceeds trial duration",
    )
    throughput = completed * OUTPUT / data["duration"]
    tail = p95(ok) if ok else None
    for key, value in [("p95_ttft_ms", tail or 0), ("output_throughput", throughput)]:
        require(
            number(data.get(key))
            and math.isclose(data[key], value, rel_tol=1e-6, abs_tol=1e-4),
            f"{name}: {key}",
        )
    return dict(
        trial=name,
        concurrency=ORDER[index],
        completed=completed,
        failed=failed,
        failure_rate=failed / N,
        ttft_p95_ms=tail,
        output_tok_s=throughput,
    )


def audit(folder):
    study = read_record(folder / "study.json")
    require(study["kind"] in ("synthetic", "operator_supplied"), "kind")
    for key in (
        "device",
        "engine_version",
        "model_revision",
        "driver",
        "server_command",
    ):
        require(isinstance(study[key], str) and study[key].strip(), f"missing {key}")
    require(study["engine_version"] == "0.35.0", "engine_version")
    expected = {trial_id(i) for i in range(len(ORDER))}
    for ext in ("json", "txt"):
        require(
            {f.stem for f in folder.glob(f"t*.{ext}")} == expected, f"trial files {ext}"
        )
    trials, previous, seconds, span = [], None, 0.0, 0.0
    for index in range(len(ORDER)):
        name = trial_id(index)
        raw = read_record(folder / f"{name}.json")
        log = (folder / f"{name}.txt").read_text()
        trials.append(validate_trial(raw, log, index))
        end = datetime.strptime(raw["date"], "%Y%m%d-%H%M%S")
        if previous:
            gap = (end - previous).total_seconds()
            require(
                gap > 0 and gap + 1 >= raw["duration"],
                f"{name}: overlapping or reordered",
            )
            span += gap
        else:
            span = raw["duration"]
        previous = end
        seconds += raw["duration"]
    cost_keys = ["billable_seconds", "hourly_usd", "other_usd"]
    require(all(number(study[k]) for k in cost_keys), "cost fields")
    require(
        study["billable_seconds"] >= seconds, "billable time shorter than measurement"
    )
    require(
        study["billable_seconds"] + 1 >= span, "billable time shorter than run span"
    )
    hours = study["billable_seconds"] / 3600
    cost = hours * study["hourly_usd"] + study["other_usd"]
    require(number(cost), "calculated cost must be finite")
    groups = {}
    for c in (16, 64):
        group = [row for row in trials if row["concurrency"] == c]
        failed = sum(row["failed"] for row in group)
        tails = [row["ttft_p95_ms"] for row in group]
        groups[c] = dict(
            attempted=N * len(group),
            failed=failed,
            failure_rate=failed / (N * len(group)),
            median_output_tok_s=median(row["output_tok_s"] for row in group),
            median_of_run_p95_ms=median(tails) if None not in tails else None,
        )
        metrics = groups[c]
        require(number(metrics["median_output_tok_s"]), "nonfinite throughput median")
        tail = metrics["median_of_run_p95_ms"]
        require(tail is None or number(tail), "nonfinite p95 median")
    return dict(
        kind=study["kind"],
        trials=trials,
        groups=groups,
        calculated_cost_usd=round(cost, 6),
        measured_seconds=seconds,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        nargs="?",
        type=Path,
        help="audit an existing folder, otherwise print plan",
    )
    args = parser.parse_args()
    if not args.folder:
        print("\n".join(commands()))
        return
    try:
        result = audit(args.folder)
    except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
        parser.exit(2, f"invalid study: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
