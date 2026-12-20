#!/usr/bin/env python3
"""표준 라이브러리만 쓰는 작은 부하 생성기 (교차검증·스모크용).

표1의 공식 수치는 `vllm bench serve` 로 잰다. 이 스크립트는
1) GPU 없이 파이프라인을 검증하고
2) 클라이언트 쪽에서 본 TTFT 분포(특히 P99)를 따로 확인하는 용도다.

정의
- TTFT: 요청 보낸 시각 → 첫 토큰 청크 도착
- TPOT: (전체 지연 − TTFT) / (출력 토큰 − 1)
- 처리량: 전체 출력 토큰 / 벽시계 시간

텍스트를 한 번 이상 받고 오류 없이 [DONE]에 도달한 요청만 성공이다.
이 하니스는 성공 요청에서 텍스트가 있는 청크 하나를 한 토큰으로 가정한다.
ttft_samples는 성공 요청 수, tpot_samples는 그중 청크가 두 개 이상인 요청 수다.
표본이 없는 통계는 JSON null로 표시한다.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import statistics
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlparse
from uuid import uuid4


@dataclass
class ReqResult:
    ok: bool
    ttft_s: float = 0.0
    e2e_s: float = 0.0
    out_tokens: int = 0
    error: str = ""


def one_request(base_url: str, model: str, prompt: str, max_tokens: int, timeout: float,
                request_id: str | None = None) -> ReqResult:
    u = urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(u.hostname, u.port, timeout=timeout)
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": max_tokens,
                       "stream": True, "ignore_eos": True, "temperature": 0})
    t0 = time.perf_counter()

    def failed(reason: str) -> ReqResult:
        return ReqResult(False, e2e_s=time.perf_counter() - t0, error=reason)

    phase = "connect/send"
    try:
        headers = {"Content-Type": "application/json"}
        if request_id is not None:
            headers["X-Request-Id"] = request_id
        conn.request("POST", "/v1/completions", body, headers)
        phase = "response headers"
        resp = conn.getresponse()
        if resp.status != 200:
            return failed(f"HTTP {resp.status}")
        phase = "first text"
        ttft = None
        n = 0
        while True:
            line = resp.readline()
            if not line:
                return failed("incomplete stream")
            line = line.strip()
            if line.startswith(b"event:") and line[6:].strip() == b"error":
                return failed("stream error")
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            try:
                ev = json.loads(payload.decode("utf-8"))
            except (UnicodeError, ValueError, RecursionError):
                return failed("invalid stream event")
            if not isinstance(ev, dict):
                return failed("invalid stream event")
            # HTTP 200 이후의 오류도 즉시 종료한다. 서버 오류 본문은 저장하지 않는다.
            if ev.get("error") is not None or ev.get("object") == "error":
                return failed("stream error")
            choices = ev.get("choices", [])
            if not isinstance(choices, list) or any(not isinstance(c, dict) for c in choices):
                return failed("invalid stream event")
            if any(c.get("finish_reason") == "error" for c in choices):
                return failed("stream error")
            if any("text" in c and not isinstance(c["text"], str) for c in choices):
                return failed("invalid stream event")
            if choices and choices[0].get("text"):
                if ttft is None:
                    phase = "stream"
                    ttft = time.perf_counter() - t0
                n += 1
        if ttft is None:
            return failed("no tokens")
        return ReqResult(True, ttft, time.perf_counter() - t0, n)
    except TimeoutError:
        return failed(f"timeout: {phase}")
    except Exception as e:  # 실패도 기록한다
        # Exception details can include bytes from the response.
        return failed(type(e).__name__)
    finally:
        conn.close()


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def percentiles_ms(samples: list[float], levels: tuple[int, ...]) -> dict:
    return {f"p{p}": round(pct(samples, p), 2) if samples else None for p in levels}


def run(base_url: str, model: str, concurrency: int, num_prompts: int,
        input_words: int | list[int], max_tokens: int, timeout: float = 600,
        *, details: bool = False) -> dict:
    if concurrency <= 0 or num_prompts <= 0:
        raise ValueError("concurrency and num_prompts must be positive")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    lengths = input_words if isinstance(input_words, list) else [input_words]
    if not lengths or any(type(size) is not int or size <= 0 for size in lengths):
        raise ValueError("input_words must contain positive integers")
    if len(lengths) > 1 and not details:
        raise ValueError("multiple input_words lengths require details")
    prompts = {size: " ".join(["hello"] * size) for size in set(lengths)}
    run_id = uuid4().hex if details else None
    records = [None] * num_prompts if details else None
    results: list[ReqResult] = []
    worker_errors: list[Exception] = []
    lock = threading.Lock()
    counter = iter(range(num_prompts))

    def worker():
        while True:
            with lock:
                if worker_errors:
                    return
                i = next(counter, None)
            if i is None:
                return
            try:
                size = lengths[i % len(lengths)]
                request_id = f"{run_id}-{i}" if details else None
                r = one_request(base_url, model, prompts[size], max_tokens, timeout, request_id)
                if records is not None:
                    # Each index belongs to one worker, independent of completion order.
                    records[i] = {
                        "request_id": request_id, "input_words": size, "ok": r.ok,
                        "error": None if r.ok else r.error,
                        "ttft_ms": round(r.ttft_s * 1000, 3) if r.ok else None,
                        "e2e_ms": round(r.e2e_s * 1000, 3),
                    }
            except Exception as exc:
                # 통신 실패는 ReqResult로 온다. 작업자 자체가 중단되면 실행을 폐기한다.
                with lock:
                    worker_errors.append(exc)
                return
            with lock:
                results.append(r)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    if len(results) != num_prompts:
        cause = worker_errors[0] if worker_errors else None
        raise RuntimeError(f"incomplete run: {len(results)}/{num_prompts} results") from cause

    ok = [r for r in results if r.ok]
    ttft_ms = [r.ttft_s * 1000 for r in ok]
    tpot_ms = [(r.e2e_s - r.ttft_s) / (r.out_tokens - 1) * 1000 for r in ok if r.out_tokens > 1]
    out_tok = sum(r.out_tokens for r in ok)
    return {
        **({"requests": records} if details else {}),
        "concurrency": concurrency,
        "timeout_s": timeout,
        "num_prompts": num_prompts,
        "completed": len(ok),
        "failed": len(results) - len(ok),
        "errors": sorted({r.error for r in results if not r.ok})[:5],
        "duration_s": round(wall, 3),
        "output_throughput_tok_s": round(out_tok / wall, 2) if wall else 0.0,
        "ttft_samples": len(ttft_ms),
        "tpot_samples": len(tpot_ms),
        "ttft_ms": {
            **percentiles_ms(ttft_ms, (50, 95, 99)),
            "mean": round(statistics.fmean(ttft_ms), 2) if ttft_ms else None,
        },
        "tpot_ms": percentiles_ms(tpot_ms, (50, 95)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    p.add_argument("--num-prompts", type=int, default=0, help="0이면 동시성×4")
    p.add_argument("--input-words", type=int, nargs="+", default=[512],
                   help="합성 입력 단어 수. 여러 길이는 --details와 함께 순환 사용")
    p.add_argument("--details", action="store_true", help="요청 ID별 길이, 결과, 지연 기록")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--timeout", type=float, default=600,
                   help="소켓 작업별 제한 시간(초). 요청 전체 기한과 다름")
    p.add_argument("--out", default="")
    a = p.parse_args()
    if any(c <= 0 for c in a.concurrency) or a.num_prompts < 0:
        p.error("--concurrency must be positive and --num-prompts must be nonnegative")
    try:
        endpoint = urlparse(a.base_url)
        if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.port == 0:
            p.error("--base-url requires an HTTP(S) host and a valid port")
    except ValueError:
        p.error("invalid --base-url")
    if not math.isfinite(a.timeout) or a.timeout <= 0:
        p.error("--timeout must be finite and positive")
    if any(size <= 0 for size in a.input_words):
        p.error("--input-words must be positive")
    if len(a.input_words) > 1 and not a.details:
        p.error("multiple --input-words lengths require --details")
    rows = []
    for c in a.concurrency:
        n = a.num_prompts or c * 4
        rows.append(run(a.base_url, a.model, c, n, a.input_words, a.max_tokens,
                        a.timeout, details=a.details))
        print(json.dumps(rows[-1], ensure_ascii=False, allow_nan=False))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
