# GPU 한 번 빌려서 표1 뽑는 순서

목표: 한 번 켜서 1시간 안에 표1까지 끝내고 끈다. 켜 둔 시간이 곧 비용이다.

## 비용 (2026-12-12 확인, 결제 전에 다시 볼 것)
| 어디서 | GPU | 시간당 |
|---|---|---|
| RunPod Community Cloud | L4 24GB | $0.44 |
| RunPod Secure Cloud | L4 24GB | $0.69 |
| Hugging Face Jobs | l4x1 | $0.80 (분 단위 과금) |

표1만: 약 1시간 → $0.44~0.80. 표1~3 전부: L4 3~4시간 + (선택) A100 1시간 → 약 $3~5.
표5(TP=2): L4 **2장**이 필요해 시간당 두 배($0.88~1.38), 2~3시간 → 약 $2~4 (위 단가 기준 단순 계산).

## 순서
1. vLLM 공식 이미지가 들어간 템플릿으로 L4 1장 Pod 생성. 디스크 40GB 이상.
   표5까지 할 거면 **L4 2장**을 고른다(1장 Pod에서는 TP=2가 서버 기동 단계에서 죽는다).
2. 접속 후:
   ```bash
   # 비공개 저장소라 인증이 필요: GitHub 개인 토큰(읽기 전용, 이 저장소만)으로
   git clone https://github.com/hskim-solv/vllm-serving-lab && cd vllm-serving-lab
   pip install -U vllm   # 이미지에 있으면 생략
   bash bench/run_sweep.sh
   ```
3. 끝나면 `results/table1/<시각>/` 폴더(env.txt, server.log, c*.json, table1.md)를 통째로 커밋.
4. **Pod 종료(Stop이 아니라 Terminate)** — 디스크 요금도 멈추게.

## 표5(TP=2·long-context)를 같은 Pod에서
```bash
bash bench/run_tp2.sh --dry-run     # 어떤 명령이 나갈지 먼저 (GPU 없이도 됨)
bash bench/run_tp2.sh               # 결과: results/tp2/<시각>/, 표: table5.md
# 한 축만 다시: TP_LIST=2 INPUT_LEN_LIST=8192 CHUNKED_LIST=on CONCURRENCY="8 32" bash bench/run_tp2.sh
```
조합 하나가 실패해도 다음 조합으로 넘어가고 `results/tp2/<시각>/failures.txt`에 남는다.
TP=2가 기동 실패하면 그 자체가 기록거리다: `server.log`의 `NCCL`·`world_size` 줄을 확인하고
`docs/failures.md`에 증상→원인→고친 것으로 옮긴다.

## PII 마스킹 프록시 (선택, 프록시를 앞에 두고 볼 때)
```bash
pip install -r requirements-proxy.txt
python3 scripts/pii_proxy.py --port 8100 --upstream http://127.0.0.1:8000 &
python3 scripts/loadgen.py --base-url http://127.0.0.1:8100 --concurrency 1 8 --max-tokens 16
```
프록시 로그에 `{"event": "pii_mask", ...}`와 차단 시 `{"event": "prompt_injection", ...}`가 한 줄씩 남는다.
프록시를 거친 수치는 표1·표5와 섞지 않는다(마스킹·프록시 홉이 지연에 더해진다).

## 2026-12-18 표1 실측 때의 실제 기록
- GPU: RunPod Secure Cloud L4 24GB (EU-RO-1), $0.69/hr + 컨테이너 디스크 50GB $0.007/hr = $0.70/hr. Community L4($0.44/hr)는 콘솔에 Out of capacity로 떴다.
- 템플릿: PyTorch - 2.8.0(`runpod/pytorch:3.1.0-cu1320-torch280-ubuntu2404`), Container Start Command 비움, Container Disk 50GB, Exposed TCP port 22.
- vllm은 템플릿에 없어서 `pip install --ignore-installed PyJWT && pip install vllm` (vllm 0.35.0, torch 2.14.0+cu130). 첫 시도가 멈춘 이유는 [failures.md F-002](failures.md).
- 서버 기동(모델 로드·torch.compile·KV 초기화) 92.65초, 스윕 자체는 동시성 1→64까지 약 2분. 배포·설치·회수 포함 Pod 총 가동 약 26분, 사용료 $0.30.
- 직접 TCP 포트 SSH가 막힌 네트워크에서는 RunPod 프록시 SSH(`ssh <podid>-<해시>@ssh.runpod.io`, PTY 셸)로도 들어갈 수 있다(SCP/SFTP 미지원 → 파일은 base64로 전송).

## 막혔을 때
- 서버가 안 뜸: `server.log` 마지막 50줄을 `docs/failures.md`에 옮기고 원인부터 적는다.
- OOM: 그 자체가 표2 재료. `GPU_UTIL`·`MAX_MODEL_LEN`만 바꿔 다시.
