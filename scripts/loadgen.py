#!/usr/bin/env python3
"""표준 라이브러리만 쓰는 작은 부하 생성기 (교차검증·스모크용).

표1의 공식 수치는 `vllm bench serve` 로 잰다. 이 스크립트는
1) GPU 없이 파이프라인을 검증하고
2) 클라이언트 쪽에서 본 TTFT 분포(특히 P99)를 따로 확인하는 용도다.

정의
- TTFT: 요청 보낸 시각 → 첫 비어 있지 않은 텍스트 청크 도착
- TPOT: (전체 지연 − TTFT) / (출력 토큰 − 1)
- 처리량: 성공 응답의 usage.completion_tokens 합계 / 벽시계 시간
- 성공 응답 하나라도 usage가 없으면 토큰 기반 지표는 null로 둔다.
"""
from __future__ import annotations

import argparse
import http.client
import json
import statistics
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlparse


@dataclass
class ReqResult:
    ok: bool
    ttft_s: float = 0.0
    e2e_s: float = 0.0
    out_tokens: int | None = None
    error: str = ""
    text_chunks: int = 0
    phases: tuple[float, float, float, float] | None = None


def one_request(base_url: str, model: str, prompt: str, max_tokens: int, timeout: float) -> ReqResult:
    u = urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(u.hostname, u.port, timeout=timeout)
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": max_tokens,
                       "stream": True, "stream_options": {"include_usage": True},
                       "ignore_eos": True, "temperature": 0})
    t0 = time.perf_counter()
    try:
        conn.connect()
        connected = time.perf_counter()
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        sent = time.perf_counter()
        resp = conn.getresponse()
        headers = time.perf_counter()
        if resp.status != 200:
            return ReqResult(False, error=f"HTTP {resp.status}")
        ttft = None
        chunks = 0
        tokens = None
        while True:
            line = resp.readline()
            if not line:
                return ReqResult(False, error="incomplete stream")
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            ev = json.loads(payload)
            if "error" in ev:
                return ReqResult(False, error="stream error")
            usage = ev.get("usage")
            if usage is not None:
                count = usage.get("completion_tokens") if isinstance(usage, dict) else None
                if type(count) is not int or not 0 < count <= max_tokens:
                    return ReqResult(False, error="invalid completion_tokens")
                if tokens is not None:
                    return ReqResult(False, error="ambiguous usage")
                tokens = count
            if ev.get("choices") and ev["choices"][0].get("text"):
                if usage is None and tokens is not None:
                    return ReqResult(False, error="text after usage")
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks += 1
        e2e = time.perf_counter() - t0
        if ttft is None:
            return ReqResult(False, e2e_s=e2e, error="no tokens")
        phases = (connected - t0, sent - connected, headers - sent, ttft - (headers - t0))
        return ReqResult(True, ttft, e2e, tokens, text_chunks=chunks, phases=phases)
    except Exception as e:  # 실패도 기록한다
        return ReqResult(False, e2e_s=time.perf_counter() - t0, error=repr(e))
    finally:
        conn.close()


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def run(base_url: str, model: str, concurrency: int, num_prompts: int,
        input_words: int, max_tokens: int, timeout: float = 600, *, timings: bool = False) -> dict:
    prompt = " ".join(["hello"] * input_words)
    results: list[ReqResult] = []
    samples = []
    lock = threading.Lock()
    counter = iter(range(num_prompts))

    def worker():
        while True:
            with lock:
                i = next(counter, None)
            if i is None:
                return
            started = time.perf_counter() - t0
            r = one_request(base_url, model, prompt, max_tokens, timeout)
            with lock:
                results.append(r)
                if timings:
                    record = {"id": i, "start": round(started * 1000, 3), "ok": r.ok,
                              "ttft": round(r.ttft_s * 1000, 3) if r.ok else None}
                    if r.phases:
                        names = ("connect", "send", "headers", "first_text")
                        record.update(zip(names, (round(t * 1000, 3) for t in r.phases)))
                    samples.append(record)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    ok = [r for r in results if r.ok]
    ttft_ms = [r.ttft_s * 1000 for r in ok]
    covered = [r for r in ok if r.out_tokens is not None]
    complete = bool(ok) and len(covered) == len(ok)
    tpot_ms = [
        (r.e2e_s - r.ttft_s) * 1000 / (r.out_tokens - 1)
        for r in covered if complete and r.out_tokens is not None and r.out_tokens > 1
    ]
    out_tok = sum(r.out_tokens for r in covered if r.out_tokens is not None)

    def percentiles(values, points):
        return {f"p{p}": round(pct(values, p), 2) if values else None for p in points}

    return {
        **({"timings_ms": sorted(samples, key=lambda s: s["id"])} if timings else {}),
        "concurrency": concurrency,
        "num_prompts": num_prompts,
        "completed": len(ok),
        "failed": len(results) - len(ok),
        "errors": sorted({r.error for r in results if not r.ok})[:5],
        "duration_s": round(wall, 3),
        "text_chunks": sum(r.text_chunks for r in ok),
        "usage_covered": len(covered),
        "output_throughput_tok_s": round(out_tok / wall, 2) if complete and wall else None,
        "ttft_ms": {
            **percentiles(ttft_ms, [50, 95, 99]),
            "mean": round(statistics.fmean(ttft_ms), 2) if ttft_ms else None,
        },
        "tpot_ms": percentiles(tpot_ms, [50, 95]),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    p.add_argument("--num-prompts", type=int, default=0, help="0이면 동시성×4")
    p.add_argument("--input-words", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--out", default="")
    p.add_argument("--timings", action="store_true",
                   help="요청별 시작 오프셋과 성공 응답의 단계별 소요 시간을 ms로 기록")
    a = p.parse_args()
    rows = []
    for c in a.concurrency:
        n = a.num_prompts or c * 4
        rows.append(run(a.base_url, a.model, c, n, a.input_words, a.max_tokens, timings=a.timings))
        print(json.dumps(rows[-1], ensure_ascii=False, allow_nan=False))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
