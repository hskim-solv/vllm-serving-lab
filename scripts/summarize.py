#!/usr/bin/env python3
"""`vllm bench serve --save-result` JSON 여러 개를 표1 마크다운으로 묶는다.

키 이름은 vLLM 버전에 따라 조금씩 달라서, 없는 값은 '—'로 남기고
절대 채워 넣지 않는다(측정 안 한 수치 금지).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

COLUMNS = [
    ("동시성", ("max_concurrency",)),
    ("완료", ("completed",)),
    ("TTFT p50 (ms)", ("median_ttft_ms", "p50_ttft_ms")),
    ("TTFT p95 (ms)", ("p95_ttft_ms",)),
    ("TTFT p99 (ms)", ("p99_ttft_ms",)),
    ("TPOT p50 (ms)", ("median_tpot_ms", "p50_tpot_ms")),
    ("출력 tok/s", ("output_throughput",)),
    ("요청/s", ("request_throughput",)),
]


def pick(d: dict, keys: tuple[str, ...]):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:,.1f}"
    return str(v)


def load(paths: list[str]) -> list[dict]:
    rows = []
    sources = set()
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        is_loadgen = isinstance(d, list)
        sources.add(is_loadgen)
        if len(sources) > 1:
            raise ValueError("loadgen과 vllm bench는 별도 표로 집계하세요.")
        if is_loadgen:
            for row in d:
                if not isinstance(row, dict) or "concurrency" not in row:
                    raise ValueError("loadgen 결과 형식을 확인하세요.")
                ttft = row.get("ttft_ms") or {}
                rows.append({
                    "_loadgen": True, "_file": os.path.basename(p),
                    "max_concurrency": row["concurrency"], "completed": row.get("completed"),
                    "p50_ttft_ms": ttft.get("p50"), "p95_ttft_ms": ttft.get("p95"),
                    "p99_ttft_ms": ttft.get("p99"),
                    "p50_tpot_ms": (row.get("tpot_ms") or {}).get("p50"),
                    "output_throughput": row.get("output_throughput_tok_s"),
                })
        else:
            d["_file"] = os.path.basename(p)
            rows.append(d)
    rows.sort(key=lambda d: (pick(d, ("max_concurrency",)) or 0))
    return rows


def to_markdown(rows: list[dict], title: str = "") -> str:
    out = []
    if rows and rows[0].get("_loadgen"):
        out += ["**loadgen 클라이언트 측정** · 첫 텍스트 청크 기준", ""]
    if title:
        out += [f"### {title}", ""]
    out.append("| " + " | ".join(c for c, _ in COLUMNS) + " |")
    out.append("|" + "---|" * len(COLUMNS))
    for d in rows:
        out.append("| " + " | ".join(fmt(pick(d, keys)) for _, keys in COLUMNS) + " |")
    missing = sorted({c for d in rows for c, keys in COLUMNS if pick(d, keys) is None})
    if missing:
        out += ["", f"_비어 있는 칸: {', '.join(missing)} — 결과 JSON에서 유효한 값을 확인할 수 없음._"]
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pattern", help="예: results/table1/*.json")
    p.add_argument("--title", default="")
    a = p.parse_args()
    paths = sorted(glob.glob(a.pattern))
    if not paths:
        raise SystemExit(f"결과 파일 없음: {a.pattern}")
    print(to_markdown(load(paths), a.title))


if __name__ == "__main__":
    main()
