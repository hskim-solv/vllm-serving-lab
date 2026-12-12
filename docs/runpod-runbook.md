# GPU 한 번 빌려서 표1 뽑는 순서

목표: 한 번 켜서 1시간 안에 표1까지 끝내고 끈다. 켜 둔 시간이 곧 비용이다.

## 비용 (2026-12-12 확인, 결제 전에 다시 볼 것)
| 어디서 | GPU | 시간당 |
|---|---|---|
| RunPod Community Cloud | L4 24GB | $0.44 |
| RunPod Secure Cloud | L4 24GB | $0.69 |
| Hugging Face Jobs | l4x1 | $0.80 (분 단위 과금) |

표1만: 약 1시간 → $0.44~0.80. 표1~3 전부: L4 3~4시간 + (선택) A100 1시간 → 약 $3~5.

## 순서
1. vLLM 공식 이미지가 들어간 템플릿으로 L4 1장 Pod 생성. 디스크 40GB 이상.
2. 접속 후:
   ```bash
   # 비공개 저장소라 인증이 필요: GitHub 개인 토큰(읽기 전용, 이 저장소만)으로
   git clone https://github.com/hskim-solv/vllm-serving-lab && cd vllm-serving-lab
   pip install -U vllm   # 이미지에 있으면 생략
   bash bench/run_sweep.sh
   ```
3. 끝나면 `results/table1/<시각>/` 폴더(env.txt, server.log, c*.json, table1.md)를 통째로 커밋.
4. **Pod 종료(Stop이 아니라 Terminate)** — 디스크 요금도 멈추게.

## 막혔을 때
- 서버가 안 뜸: `server.log` 마지막 50줄을 `docs/failures.md`에 옮기고 원인부터 적는다.
- OOM: 그 자체가 표2 재료. `GPU_UTIL`·`MAX_MODEL_LEN`만 바꿔 다시.
