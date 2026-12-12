#!/usr/bin/env python3
"""KV 캐시 메모리 계산기 (측정이 아니라 산수).

모델 config 값만으로 토큰당 KV 바이트와, 주어진 GPU 메모리에서
동시에 몇 개의 시퀀스를 KV에 올릴 수 있는지 어림한다.
실제 vLLM은 활성화·CUDA graph·블록 단편화 몫을 더 쓰므로
이 숫자는 '상한'이고, 표2의 실측과 비교하는 용도다.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

GIB = 1024**3


@dataclass(frozen=True)
class ModelShape:
    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    weight_bytes: int  # 디스크 safetensors 합계(대략 로드 크기)


# Qwen/Qwen2.5-7B-Instruct-AWQ config.json (2026-12-12 확인)
QWEN25_7B_AWQ = ModelShape(
    name="Qwen2.5-7B-Instruct-AWQ",
    num_layers=28,
    num_kv_heads=4,
    head_dim=128,
    weight_bytes=5_570_000_000,
)


def kv_bytes_per_token(m: ModelShape, kv_dtype_bytes: int = 2) -> int:
    """K와 V 두 개 × 층 × KV 헤드 × 헤드 차원 × dtype 바이트."""
    return 2 * m.num_layers * m.num_kv_heads * m.head_dim * kv_dtype_bytes


def kv_budget_bytes(gpu_gib: float, util: float, weight_bytes: int, overhead_gib: float) -> int:
    """gpu_memory_utilization 중 가중치·기타 몫을 빼고 KV에 남는 바이트."""
    return int(gpu_gib * GIB * util - weight_bytes - overhead_gib * GIB)


def max_tokens_in_kv(budget: int, per_token: int) -> int:
    return max(budget, 0) // per_token


def report(m: ModelShape, gpu_gib: float, util: float, overhead_gib: float,
           kv_dtype_bytes: int, seq_lens: list[int]) -> dict:
    per_tok = kv_bytes_per_token(m, kv_dtype_bytes)
    budget = kv_budget_bytes(gpu_gib, util, m.weight_bytes, overhead_gib)
    tokens = max_tokens_in_kv(budget, per_tok)
    return {
        "model": m.name,
        "gpu_gib": gpu_gib,
        "gpu_memory_utilization": util,
        "kv_dtype_bytes": kv_dtype_bytes,
        "kv_bytes_per_token": per_tok,
        "kv_budget_gib": round(budget / GIB, 2),
        "max_tokens_in_kv": tokens,
        "max_concurrent_seqs_by_len": {L: tokens // L for L in seq_lens},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-gib", type=float, default=22.5, help="GPU 메모리(GiB). L4·A10G는 24GB 표기, nvidia-smi 기준 약 22.5GiB(실측으로 교체)")
    p.add_argument("--util", type=float, default=0.90, help="vLLM --gpu-memory-utilization")
    p.add_argument("--overhead-gib", type=float, default=1.5,
                   help="활성화·CUDA graph 등 어림값(가정). 실측으로 교체할 것")
    p.add_argument("--kv-dtype-bytes", type=int, default=2, help="fp16=2, fp8=1")
    p.add_argument("--seq-lens", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 32768])
    a = p.parse_args()
    out = report(QWEN25_7B_AWQ, a.gpu_gib, a.util, a.overhead_gib, a.kv_dtype_bytes, a.seq_lens)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
