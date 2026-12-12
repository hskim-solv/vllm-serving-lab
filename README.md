# vllm-serving-lab

24GB GPU 한 장(L4)에서 7B 모델(Qwen2.5-7B-Instruct-AWQ)을 vLLM으로 서빙하며
**동시성이 늘 때 첫 토큰 지연(TTFT)과 처리량이 어떻게 변하는지** 직접 재고, 그 결과로 서빙 구성을 결정한 기록입니다.

> 상태 (2026-12-12): 측정 하니스와 계획만 있습니다. 아래 표의 수치는 아직 비어 있고, 직접 잰 값만 채웁니다.

## 결과
| 표 | 내용 | 상태 |
|---|---|---|
| 표1 | 동시성 1/4/16/64 → TTFT p50·p95·p99, TPOT, 출력 tok/s | 미측정 |
| 표2 | 일부러 OOM → `gpu_memory_utilization`·`max_model_len` 튜닝 | 미측정 |
| 표3 | AWQ vs fp16, 100만 토큰당 비용 | 미측정 |
| 표4 | prefix caching·chunked prefill on/off | 미측정 |

결정 기록: [ADR 0001 더 큰 GPU 대신 4bit 양자화](docs/adr/0001-quantization-over-bigger-gpu.md) (초안)
실패 기록: [docs/failures.md](docs/failures.md)

## 구성
```
bench/run_sweep.sh      GPU 위에서 서버 띄우고 동시성 스윕 → results/table1/<시각>/
scripts/summarize.py    vllm bench 결과 JSON → 표1 마크다운 (없는 값은 채우지 않음)
scripts/kv_calc.py      config 값으로 KV 캐시 몫 계산 (계산값, 실측 비교용)
scripts/loadgen.py      표준 라이브러리만 쓰는 교차검증용 부하 생성기
scripts/mock_server.py  GPU 없이 하니스를 검증하는 가짜 스트리밍 서버
docs/                   실험 계획, KV 산수, 런북, 면접 메모
```

## 바로 해 보기 (GPU 없이)
```bash
make test          # 하니스 테스트
make smoke         # 가짜 서버에 부하 걸어 보기
make kv            # KV 캐시 계산
```

## GPU에서
[docs/runpod-runbook.md](docs/runpod-runbook.md) 순서대로 `bash bench/run_sweep.sh` 한 번.

---
**English summary.** Measuring how TTFT and throughput change with concurrency when serving Qwen2.5-7B-Instruct-AWQ on a single 24GB L4 with vLLM, and deciding the serving setup from those numbers. Only measured values go into the tables; anything not yet measured is marked as such.
