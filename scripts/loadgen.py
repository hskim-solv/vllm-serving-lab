#!/usr/bin/env python3
"""표준 라이브러리만 쓰는 작은 부하 생성기 (교차검증·스모크용).

표1의 공식 수치는 `vllm bench serve` 로 잰다. 이 스크립트는
1) GPU 없이 파이프라인을 검증하고
2) 클라이언트 쪽에서 본 TTFT 분포(특히 P99)를 따로 확인하는 용도다.

정의
- TTFT: 요청 보낸 시각 → 첫 토큰 청크 도착
- TPOT: (전체 지연 − TTFT) / (출력 토큰 − 1)
- 처리량: 전체 출력 토큰 / 벽시계 시간
"""
from __future__ import annotations

import argparse
import http.client
import json
import statistics
import threading
import time
from dataclasses import dataclass, asdict
from urllib.parse import urlparse


@dataclass
class ReqResult:
    ok: bool
    ttft_s: float = 0.0
    e2e_s: float = 0.0
    out_tokens: int = 0
    error: str = ""


def one_request(base_url: str, model: str, prompt: str, max_tokens: int, timeout: float) -> ReqResult:
    u = urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(u.hostname, u.port, timeout=timeout)
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": max_tokens,
                       "stream": True, "ignore_eos": True, "temperature": 0})
    t0 = time.perf_counter()
    try:
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            return ReqResult(False, error=f"HTTP {resp.status}")
        ttft = None
        n = 0
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            ev = json.loads(payload)
            if ev.get("choices") and ev["choices"][0].get("text"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                n += 1
        e2e = time.perf_counter() - t0
        if ttft is None:
            return ReqResult(False, e2e_s=e2e, error="no tokens")
        return ReqResult(True, ttft, e2e, n)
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
        input_words: int, max_tokens: int, timeout: float = 600) -> dict:
    prompt = " ".join(["hello"] * input_words)
    results: list[ReqResult] = []
    lock = threading.Lock()
    counter = iter(range(num_prompts))

    def worker():
        while True:
            with lock:
                i = next(counter, None)
            if i is None:
                return
            r = one_request(base_url, model, prompt, max_tokens, timeout)
            with lock:
                results.append(r)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    ok = [r for r in results if r.ok]
    ttft_ms = [r.ttft_s * 1000 for r in ok]
    tpot_ms = [(r.e2e_s - r.ttft_s) / (r.out_tokens - 1) * 1000 for r in ok if r.out_tokens > 1]
    out_tok = sum(r.out_tokens for r in ok)
    return {
        "concurrency": concurrency,
        "num_prompts": num_prompts,
        "completed": len(ok),
        "failed": len(results) - len(ok),
        "errors": sorted({r.error for r in results if not r.ok})[:5],
        "duration_s": round(wall, 3),
        "output_throughput_tok_s": round(out_tok / wall, 2) if wall else 0.0,
        "ttft_ms": {"p50": round(pct(ttft_ms, 50), 2), "p95": round(pct(ttft_ms, 95), 2),
                    "p99": round(pct(ttft_ms, 99), 2),
                    "mean": round(statistics.fmean(ttft_ms), 2) if ttft_ms else float("nan")},
        "tpot_ms": {"p50": round(pct(tpot_ms, 50), 2), "p95": round(pct(tpot_ms, 95), 2)},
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
    a = p.parse_args()
    rows = []
    for c in a.concurrency:
        n = a.num_prompts or c * 4
        rows.append(run(a.base_url, a.model, c, n, a.input_words, a.max_tokens))
        print(json.dumps(rows[-1], ensure_ascii=False))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
