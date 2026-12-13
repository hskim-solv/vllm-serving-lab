#!/usr/bin/env python3
"""표5: GPU 1장 vs 2장(TP=2)·long-context·chunked prefill 결과를 마크다운으로 묶는다.

`bench/run_tp2.sh`가 남긴 폴더 구조를 읽는다.

    results/tp2/<시각>/tp1_in512_cpon/meta.json, c1.json, c8.json ...
    results/tp2/<시각>/tp2_in8192_cpoff/meta.json, c1.json, ...

규칙은 표1과 같다. 결과 JSON에 없는 값은 '—'로 남기고 절대 채워 넣지 않는다.
확장 효율은 TP1 대비 실측 처리량만으로 계산한다:

    확장 효율(%) = (TP_n tok/s / TP_1 tok/s) / (TP_n / 1) × 100
    GPU당 tok/s   = 출력 tok/s / TP
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunRow:
    tp: int
    input_len: int
    chunked_prefill: bool
    concurrency: int
    completed: int | None
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    tpot_p50_ms: float | None
    output_throughput: float | None


@dataclass(frozen=True)
class Combo:
    dirname: str
    tp: int
    input_len: int
    chunked_prefill: bool
    vram_mib: tuple[int, ...]
    rows: tuple[RunRow, ...]


def pick(record: dict, keys: tuple[str, ...]) -> float | int | None:
    """vLLM 버전마다 키 이름이 달라서 후보를 차례로 본다. 없으면 None."""
    for key in keys:
        value = record.get(key)
        if value is not None:
            return value
    return None


def parse_smi_memory_mib(snapshot: str | None) -> tuple[int, ...]:
    """`nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv` 출력에서
    GPU별 사용 중 메모리(MiB)만 뽑는다. 줄마다 첫 MiB 값이 memory.used다."""
    if not snapshot:
        return ()
    values: list[int] = []
    for line in snapshot.splitlines():
        match = re.search(r"(\d+)\s*MiB", line)
        if match:
            values.append(int(match.group(1)))
    return tuple(values)


def scaling_efficiency(
    baseline_throughput: float, baseline_tp: int, throughput: float, tp: int
) -> float:
    """TP를 늘린 만큼 처리량이 늘었는지 비율로. 100%면 선형 확장."""
    if baseline_throughput <= 0 or throughput <= 0:
        raise ValueError("throughput must be positive")
    if baseline_tp <= 0 or tp <= 0:
        raise ValueError("tensor parallel size must be positive")
    return (throughput / baseline_throughput) / (tp / baseline_tp) * 100.0


def load_combo(directory: Path) -> Combo | None:
    meta_path = directory / "meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    vram = parse_smi_memory_mib(
        (directory / "smi_after_load.txt").read_text(encoding="utf-8")
        if (directory / "smi_after_load.txt").exists()
        else None
    )
    rows: list[RunRow] = []
    for path in sorted(directory.glob("c*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            RunRow(
                tp=int(meta["tensor_parallel_size"]),
                input_len=int(meta["input_len"]),
                chunked_prefill=bool(meta["chunked_prefill"]),
                concurrency=int(pick(record, ("max_concurrency",)) or 0),
                completed=pick(record, ("completed",)),
                ttft_p50_ms=pick(record, ("median_ttft_ms", "p50_ttft_ms")),
                ttft_p95_ms=pick(record, ("p95_ttft_ms",)),
                tpot_p50_ms=pick(record, ("median_tpot_ms", "p50_tpot_ms")),
                output_throughput=pick(record, ("output_throughput",)),
            )
        )
    rows.sort(key=lambda row: row.concurrency)
    return Combo(
        dirname=directory.name,
        tp=int(meta["tensor_parallel_size"]),
        input_len=int(meta["input_len"]),
        chunked_prefill=bool(meta["chunked_prefill"]),
        vram_mib=vram,
        rows=tuple(rows),
    )


def load_combos(results_dir: Path) -> list[Combo]:
    combos = [load_combo(path) for path in sorted(results_dir.iterdir()) if path.is_dir()]
    loaded = [combo for combo in combos if combo is not None and combo.rows]
    loaded.sort(key=lambda combo: (combo.tp, combo.input_len, not combo.chunked_prefill))
    return loaded


def fmt(value: float | int | None, pattern: str = ".1f") -> str:
    if value is None:
        return "—"
    return format(value, pattern)


def fmt_vram(vram: tuple[int, ...]) -> str:
    return " / ".join(f"{value:,}" for value in vram) if vram else "—"


def _per_gpu(throughput: float | None, tp: int) -> float | None:
    if throughput is None:
        return None
    return throughput / tp


def _table_a(combos: list[Combo]) -> list[str]:
    header = (
        "| TP | 입력 토큰 | chunked prefill | 동시성 | 완료 | TTFT p50 (ms) | TTFT p95 (ms) "
        "| TPOT p50 (ms) | 출력 tok/s | GPU당 tok/s | GPU당 VRAM (MiB) |"
    )
    lines = ["### 표5a. 실행별 결과", "", header, "|" + "---|" * 4 + "---:|---:|---:|---:|---:|---:|---|"]
    for combo in combos:
        for row in combo.rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(row.tp),
                        str(row.input_len),
                        "on" if row.chunked_prefill else "off",
                        str(row.concurrency),
                        "—" if row.completed is None else str(int(row.completed)),
                        fmt(row.ttft_p50_ms),
                        fmt(row.ttft_p95_ms),
                        fmt(row.tpot_p50_ms),
                        fmt(row.output_throughput),
                        fmt(_per_gpu(row.output_throughput, row.tp)),
                        fmt_vram(combo.vram_mib),
                    ]
                )
                + " |"
            )
    return lines


def _table_b(combos: list[Combo]) -> list[str]:
    """TP1 기준선이 있는 칸만 비교한다. 기준선이 없으면 행을 만들지 않는다."""
    by_key: dict[tuple[int, bool, int, int], RunRow] = {}
    for combo in combos:
        for row in combo.rows:
            by_key[(row.input_len, row.chunked_prefill, row.concurrency, row.tp)] = row

    header = (
        "| 입력 토큰 | chunked prefill | 동시성 | tok/s TP1 | tok/s TP2 "
        "| 확장 효율 | TTFT p50 비 (TP2/TP1) | TPOT p50 비 (TP2/TP1) |"
    )
    lines = ["", "### 표5b. TP=2 확장 효율 (TP=1 실측 대비)", "", header, "|" + "---|" * 3 + "---:|---:|---:|---:|---:|"]
    compared = 0
    keys = sorted({(input_len, chunked, concurrency) for input_len, chunked, concurrency, _ in by_key})
    for input_len, chunked, concurrency in keys:
        baseline = by_key.get((input_len, chunked, concurrency, 1))
        scaled = by_key.get((input_len, chunked, concurrency, 2))
        if baseline is None or scaled is None:
            continue
        if baseline.output_throughput is None or scaled.output_throughput is None:
            continue
        compared += 1
        efficiency = scaling_efficiency(
            baseline.output_throughput, baseline.tp, scaled.output_throughput, scaled.tp
        )
        ttft_ratio = (
            scaled.ttft_p50_ms / baseline.ttft_p50_ms
            if scaled.ttft_p50_ms is not None and baseline.ttft_p50_ms
            else None
        )
        tpot_ratio = (
            scaled.tpot_p50_ms / baseline.tpot_p50_ms
            if scaled.tpot_p50_ms is not None and baseline.tpot_p50_ms
            else None
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(input_len),
                    "on" if chunked else "off",
                    str(concurrency),
                    fmt(baseline.output_throughput),
                    fmt(scaled.output_throughput),
                    fmt(efficiency, ".0f") + "%",
                    fmt(ttft_ratio, ".2f"),
                    fmt(tpot_ratio, ".2f"),
                ]
            )
            + " |"
        )
    if not compared:
        lines += ["", "_TP1과 TP2를 같은 조건에서 모두 잰 칸이 없어 비교표를 만들지 않았다._"]
    return lines


def render(combos: list[Combo], title: str = "") -> str:
    if not combos:
        return "결과 없음: bench/run_tp2.sh 로 만든 tp*_in*_cp* 폴더가 없다.\n"
    lines: list[str] = []
    if title:
        lines += [f"### {title}", ""]
    lines += _table_a(combos)
    lines += _table_b(combos)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path, help="예: results/tp2/20261217-2100")
    parser.add_argument("--title", default="")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if not args.results_dir.is_dir():
        raise SystemExit(f"결과 폴더 없음: {args.results_dir}")
    table = render(load_combos(args.results_dir), args.title)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
