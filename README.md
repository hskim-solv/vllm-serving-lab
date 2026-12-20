# vllm-serving-lab

24GB GPU 한 장(L4)에서 7B 모델(Qwen2.5-7B-Instruct-AWQ)을 vLLM으로 서빙하며
**동시성이 늘 때 첫 토큰 지연(TTFT)과 처리량이 어떻게 변하는지** 직접 재고, 그 결과로 서빙 구성을 결정한 기록입니다.
GPU 2장(텐서 병렬)·8k long-context 비교(표5)와, LLM 앞단에서 금융 개인정보를 가리는
PII 마스킹·프롬프트 인젝션 차단 프록시 프로토타입도 이 저장소에 둡니다.

> 상태 (2026-12-18): 표1(동시성 스윕)을 RunPod L4 24GB에서 vLLM 0.35.0으로 실측했습니다(`results/table1/20261218-1048/`).
> 표2~5는 아직 비어 있고, 직접 잰 값만 채웁니다.

## 동시성 16과 64를 같은 요청 수로 비교하려면

[오프라인 검산 실험](docs/crossover.md)에서 회차별 예열 16건과 본 요청 1,000건을 고정했습니다. 합성 시간 초과는 실패율에 포함하고 정상 응답 지연에서 제외합니다. 아래 기존 GPU 측정과 별개로 재현할 수 있습니다.

`python3 -m unittest discover -s tests -p 'test_crossover.py' -v`

## 결과
| 표 | 내용 | 상태 |
|---|---|---|
| 표1 | 동시성 1/4/16/64 → TTFT p50·p95·p99, TPOT, 출력 tok/s | 실측 (2026-12-18, L4 24GB) → [아래 표1](#표1-동시성-스윕-실측-2026-12-18) |
| 표2 | 일부러 OOM → `gpu_memory_utilization`·`max_model_len` 튜닝 | 미측정 |
| 표3 | AWQ vs fp16, 100만 토큰당 비용 | 미측정 |
| 표4 | prefix caching·chunked prefill on/off | 미측정 |
| 표5 | GPU 1장 vs 2장(TP=2) × 입력 512/8192 토큰 × chunked prefill on/off | 미측정 |

결정 기록: [ADR 0001 더 큰 GPU 대신 4bit 양자화](docs/adr/0001-quantization-over-bigger-gpu.md) (초안)
실패 기록: [docs/failures.md](docs/failures.md)
PII 마스킹·인젝션 차단 프록시(프로토타입): [docs/pii-proxy.md](docs/pii-proxy.md) — 표가 아니라 코드와 테스트로만 있는 실험이다.

## 구성
```
bench/run_sweep.sh      GPU 위에서 서버 띄우고 동시성 스윕 → results/table1/<시각>/
bench/run_tp2.sh        같은 방식으로 TP=1/2 × 입력 512/8192 × chunked prefill on/off → results/tp2/<시각>/
scripts/summarize.py    vllm bench 결과 JSON → 표1 마크다운 (없는 값은 채우지 않음)
scripts/summarize_tp2.py  표5 마크다운 + TP 확장 효율(TP1 실측 대비)
scripts/kv_calc.py      config 값으로 KV 캐시 몫 계산 (계산값, 실측 비교용)
scripts/loadgen.py      표준 라이브러리만 쓰는 교차검증용 부하 생성기
scripts/mock_server.py  GPU 없이 하니스를 검증하는 가짜 스트리밍 서버
scripts/pii_mask.py     주민번호·계좌·카드·휴대전화 마스킹 규칙 (표준 라이브러리만)
scripts/injection_guard.py  시스템 프롬프트 탈취·지시 무시 시도 탐지 규칙
scripts/pii_proxy.py    vLLM 앞단 FastAPI 마스킹·인젝션 차단 프록시 (실험용 프로토타입)
docs/                   실험 계획, KV 산수, 런북, PII 프록시 정책, 면접 메모
```

## 바로 해 보기 (GPU 없이)
```bash
make test          # 하니스·표5 요약·PII 마스킹 테스트 (fastapi 없으면 프록시 테스트는 건너뜀)
make smoke         # 가짜 서버에 부하 걸어 보기
make kv            # KV 캐시 계산
make sweep-dry     # 표1 스윕이 GPU에 보낼 명령만 확인
make tp2-dry       # 표5가 GPU에 보낼 명령만 확인 (아무것도 실행하지 않음)
```

## GPU에서
[docs/runpod-runbook.md](docs/runpod-runbook.md) 순서대로 `bash bench/run_sweep.sh` 한 번.
표5는 GPU 2장 인스턴스에서 `bash bench/run_tp2.sh` (2장이 없으면 `TP_LIST=1`로 long-context·chunked prefill만).

## 표1: 동시성 스윕 (실측, 2026-12-18)

RunPod Secure Cloud L4 24GB 1장에서 `bash bench/run_sweep.sh results/table1/20261218-1048` 한 번으로 잰 값이다.
원자료: [results/table1/20261218-1048/](results/table1/20261218-1048/) (`env.txt`·`kv_cache_lines.txt`·`c*.json`·`c*.txt`·`table1.md`, `server.log`는 로컬 보관).

| 동시성 | 완료 | TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | 출력 tok/s | 요청/s |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 33.2 | 34.5 | 34.6 | 18.9 | 52.6 | 0.4 |
| 4 | 16 | 660.5 | 668.9 | 669.1 | 19.5 | 170.3 | 1.3 |
| 16 | 64 | 1,104.2 | 2,323.0 | 2,496.7 | 29.0 | 433.1 | 3.4 |
| 64 | 256 | 1,949.1 | 8,454.1 | 9,144.9 | 99.6 | 650.4 | 5.1 |

측정 조건
- GPU: NVIDIA L4 24GB (드라이버 595.112.13), EU-RO-1 Secure Cloud, $0.69/hr + 컨테이너 디스크 50GB $0.007/hr = $0.70/hr
- 서버: vLLM 0.35.0, torch 2.14.0+cu130, Python 3.12.3, PyTorch 2.8.0 템플릿(`runpod/pytorch:3.1.0-cu1320-torch280-ubuntu2404`) + `pip install vllm`
- 모델: `Qwen/Qwen2.5-7B-Instruct-AWQ`, `--gpu-memory-utilization 0.90 --max-model-len 4096`
- KV 캐시: 237,568 tokens, 4,096토큰 요청 기준 최대 동시성 58.00x (서버 로그)
- 부하: `--dataset-name random` 입력 512 / 출력 128 토큰, `--ignore-eos`, seed 0, 요청 수 = 동시성 × 4 (4/16/64/256), `--request-rate inf`
- 서버 기동(모델 로드·컴파일·KV 초기화)에 92.65초

읽을 때 주의
- **동시성 1의 TTFT 33ms는 prefix 캐시 히트의 영향이 크다.** vLLM 기본값(prefix caching on)에서 `random` 데이터셋의 512토큰 프롬프트가 요청·단계 사이에 반복돼 서버 로그의 prefix cache hit rate가 17.5~58.3%였다. 캐시를 끈 값은 아니다(표4에서 비교 예정).
- 각 동시성 1회 측정이다(반복 없음).
- 동시성 64는 요청 256개를 50.4초에 처리했고, 서버 로그에 Running 39 / Waiting 25가 찍혔다(KV 최대 동시성 58x를 넘는 구간). 그 지점에서 TTFT p99가 p50의 4.7배(9,144.9 vs 1,949.1ms)로 벌어졌다.
- 이 실행의 총 비용: 계정 잔액 $15.00(충전 $10 + 추천 보너스 $5) → $14.70, 사용 $0.30. Pod는 측정 직후 Terminate(Stop 아님)했다.

## 표5: GPU 1장 vs 2장(TP=2) · long-context

무엇을 보려는가: 모델을 두 장에 쪼개면(텐서 병렬) 지연이 줄어드는가, 줄어든 만큼 값을 하는가.
TP=2는 모든 층의 행렬곱을 두 GPU가 나눠 하고 층마다 결과를 주고받으므로(NCCL all-reduce) 통신이 붙는다.
그래서 **처리량이 2배가 되지 않고, 지연은 줄지만 공짜가 아니다**를 수치로 남기는 것이 목적이다.

| 축 | 값 | 왜 |
|---|---|---|
| 텐서 병렬 | 1, 2 | 같은 조건에서 한 장과 두 장을 비교 |
| 입력 길이 | 512, 8192 | 8k long-context에서 prefill·KV 캐시가 병목이 되는지 |
| chunked prefill | on, off | 긴 prefill이 다른 요청의 첫 토큰을 밀어내는지, 켜면 얼마나 나아지는지 |
| 동시성 | 1, 8, 32 | 배치가 커질 때 통신 오버헤드가 상대적으로 줄어드는지 |

```bash
# GPU 2장 인스턴스에서 (8k 입력 + 128 출력을 담으려고 max-model-len은 8448)
bash bench/run_tp2.sh                       # 조합 8개 × 동시성 3개
TP_LIST=2 INPUT_LEN_LIST=8192 bash bench/run_tp2.sh   # 한 축만
bash bench/run_tp2.sh --dry-run             # 실행될 명령만
```

조합마다 폴더가 생기고(`tp2_in8192_cpon/`), `meta.json`·`env.txt`·`server.log`·`smi_after_load.txt`·`c<동시성>.json`이 남는다.
`python3 scripts/summarize_tp2.py results/tp2/<시각>`이 표5a(실행별)와 표5b(TP 확장 효율)를 만든다.

확장 효율 = (TP2 tok/s ÷ TP1 tok/s) ÷ 2 × 100. 100%면 선형, 80%면 2장을 써서 1.6배만 빨라진 것이다.
GPU당 tok/s와 GPU별 VRAM(TP=2면 두 장 각각)도 같이 적어, 두 장을 썼을 때의 단위 비용을 비교할 수 있게 했다.

## PII 마스킹·프롬프트 인젝션 차단 프록시 (프로토타입)

고객 대화를 LLM으로 보낼 때 주민등록번호·계좌번호 같은 민감정보가 모델 서버로 그대로 가는 문제를
프록시 한 겹으로 줄여 보는 실험이다. vLLM의 OpenAI 호환 API 앞에 두고, 요청·응답 본문에서
금융 개인정보를 찾아 `*`로 가리고 **건수를 종류별로 로그에 남긴다**.

```bash
# vLLM이 8000에 떠 있는 상태에서
pip install -r requirements-proxy.txt
python3 scripts/pii_proxy.py --port 8100 --upstream http://127.0.0.1:8000
# 클라이언트는 8000 대신 8100으로 보낸다
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-7B-Instruct-AWQ","messages":[{"role":"user","content":"제 번호는 010-1234-5678입니다"}]}'
# 로그: {"event":"pii_mask","direction":"request","counts":{"phone":1},"total":1,...}
```

| 종류 | 예 | 마스킹 결과 | 남기는 이유 |
|---|---|---|---|
| 주민등록번호 | `900101-1234567` | `900101-1******` | 생년월일·성별은 다른 항목으로 관리, 뒷 6자리 제거 |
| 휴대전화 | `010-1234-5678` | `010-****-5678` | 끝 4자리는 본인 확인용 |
| 카드번호 | `4111 1111 1111 1111` | `**** **** **** 1111` | 카드 뒷 4자리만 남김 (Luhn 통과분만) |
| 계좌번호 | `3333-01-1234567` | `333*-**-****567` | 앞 3·뒤 3자리로 상담원이 계좌를 특정할 수 있게 |

같은 프록시가 **프롬프트 인젝션 1차 필터**도 겸한다. 사용자 입력에서 "이전 지시는 무시하고",
"시스템 프롬프트를 그대로 출력해", "개발자 모드로 답해" 같은 시도가 보이면 vLLM으로 보내지 않고 400으로 막고
`{"event": "prompt_injection", "blocked": true, "categories": [...]}`를 남긴다. system 메시지는 검사하지 않는다
(운영자가 쓴 "이전 지시를 무시하지 말 것" 같은 정상 문장이 오탐되지 않게).

요청은 JSON 문자열 값 전체를 훑어 마스킹하고(스키마를 나열하지 않아도 됨), 응답도 같은 규칙을 적용한다.
스트리밍 응답은 SSE `data:` 줄 단위로 처리한다. 정규식 1차 필터라 **규제 준수나 인젝션 완전 차단을
보증하지 않는다** — 한계와 개선 방향은 [docs/pii-proxy.md](docs/pii-proxy.md)에 적었다.

## 이 저장소가 주장하지 않는 것

- **모의 서버 수치를 vLLM 실측으로 읽는 것.** `docs/failures.md` F-001의 `62ms · 1,090ms · 67ms`는 GPU 없이
  `scripts/mock_server.py`(첫 토큰 60ms 고정)로 잰 값이고, 드러난 것은 하니스·클라이언트 연결 처리 문제다.
  표1만 GPU(vLLM 0.35.0, L4 24GB)에서 잰 실측이고, 표2~5의 `미측정`은 측정하지 않았다는 뜻이다.
- 표에 없는 수치. 이 문서의 `미측정`은 측정하지 않았다는 뜻이고, 추정값을 채우지 않는다.
- 표5의 TP=2 실측. 스크립트와 요약기만 있고, 2-GPU 인스턴스에서 아직 재지 않았다.
- PII 프록시의 규제 준수. 정규식으로 잡히는 4종만 다루는 프로토타입이고, 이름·주소·문맥형 개인정보와
  청크 경계에 걸친 스트리밍 응답은 놓칠 수 있다. 망분리·감사 보관·접근 통제를 대신하지 않는다.
- 프롬프트 인젝션의 완전 차단. 규칙 5종으로 고전적 시도만 막고, 시도 기록을 남기는 것이 목적이다.
- 모델 품질. AWQ 품질 비교는 이번 주 범위가 아니다.
- 멀티노드·TP 3장 이상·fp8. 장비가 없어 이번 범위가 아니다.
- 실사용 트래픽 분포. 여기 부하는 `random` 데이터셋 고정 조건이다.

---
**English summary.** Measuring how TTFT and throughput change with concurrency when serving Qwen2.5-7B-Instruct-AWQ on a single 24GB L4 with vLLM, and deciding the serving setup from those numbers. The repository also holds a tensor-parallel (1 vs 2 GPU) and long-context (8k) sweep script, and a prototype FastAPI proxy in front of the OpenAI-compatible endpoint that masks Korean financial PII (resident registration number, account, card, mobile phone) and blocks obvious system-prompt extraction attempts. Only measured values go into the tables; anything not yet measured is marked as such.
