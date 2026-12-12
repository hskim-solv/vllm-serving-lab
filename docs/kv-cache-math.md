# KV 캐시 산수 (Qwen2.5-7B-Instruct-AWQ)

config.json에서 필요한 값만 가져온다 (2026-12-12 Hugging Face Hub에서 확인).

| 값 | 크기 |
|---|---|
| num_hidden_layers | 28 |
| num_key_value_heads | 4 (GQA, 쿼리 헤드는 28) |
| head_dim | 3584 / 28 = 128 |
| 가중치 파일 합계 | 약 5.57GB |

토큰 하나의 KV = K와 V(2) × 28층 × 4헤드 × 128 × 2바이트(fp16) = **57,344바이트 = 56KiB**.
fp8 KV면 절반인 28KiB.

GQA가 없었다면(KV 헤드 28개) 토큰당 392KiB로 7배였다. 7B가 24GB 카드에서 동시 수십 명을 받을 수 있는 이유의 절반이 이것이다.

## 24GB 카드에서 어림 (계산값, 실측 아님)
`python scripts/kv_calc.py` 기본값: GPU 22.5GiB, utilization 0.90, 기타 1.5GiB 가정.

- KV에 쓸 수 있는 몫: 약 13GiB 안팎
- 담을 수 있는 토큰: 약 25만 개
- 시퀀스 길이 4096이면 동시 약 60개, 32768이면 7개 안팎

"기타 1.5GiB"는 가정이다. 실제 값은 vLLM 기동 로그의 KV 블록 수에서 거꾸로 구해 이 문서를 고친다.
