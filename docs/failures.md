# 실패 기록

잘 된 것보다 막힌 것을 먼저 남긴다. 각 항목: 증상 → 원인 → 고친 것 → 배운 것.

> **측정 대상 표기**: 아래 F-001의 `62ms · 1,090ms · 67ms`는 **모의(mock) 서버**
> (`scripts/mock_server.py`, 첫 토큰 지연 60ms 고정) 측정값이다. GPU에서 vLLM으로 잰 값이
> 아니다. 여기서 드러난 것은 모델 지연이 아니라 하니스·클라이언트 쪽 연결 처리 문제이며,
> 같은 확인 순서를 GPU 서버에도 적용하자는 것이 이 기록의 목적이다.

## F-001 (2026-12-12) 가짜 서버로 하니스를 돌렸더니 TTFT p99만 1초 튐

- 측정 대상: 모의 서버(`scripts/mock_server.py`, GPU·vLLM 미사용). 실측 표가 아니다.
- 증상: 첫 토큰 지연을 60ms로 고정한 가짜 서버에 동시성 16을 걸었더니 p50은 62ms인데 p99가 1,090ms.
- 원인: 파이썬 `ThreadingHTTPServer`의 listen 대기열 기본값이 5. 연결이 한꺼번에 몰리면 일부 SYN이 버려지고, 클라이언트 커널이 약 1초 뒤 다시 보낸다. 그 1초가 TTFT에 그대로 들어갔다.
- 고친 것: 대기열을 256으로 늘림 → 같은 조건에서 p99 67ms.
- 배운 것: **p50은 멀쩡한데 p99만 튀면 모델보다 먼저 연결·큐 단계를 의심한다.** GPU 서버에서도 같은 순서로 본다(로드밸런서·연결 수 제한 → 스케줄러 대기열 → prefill 경합). `docs/interview-notes.md` 참고.

## F-002 (2026-12-18) RunPod PyTorch 템플릿에서 `pip install vllm`이 PyJWT를 못 지워 실패

- 증상: RunPod PyTorch 템플릿(`runpod/pytorch:3.1.0-cu1320-torch280-ubuntu2404`)에서 `pip install vllm`이 vllm 0.35.0과 의존성을 다 받은 뒤 `error: uninstall-no-record-file × Cannot uninstall PyJWT 2.7.0 — The package's contents are unknown: no RECORD file was found for PyJWT.`로 종료(EXIT=1). 이 과정에서 triton 3.4.0·setuptools 81.0.0은 이미 제거된 상태가 됐고 torch는 triton 3.8.0으로 계속 동작했다.
- 원인: 이미지의 PyJWT 2.7.0은 Debian 패키지로 설치돼 pip용 RECORD 파일이 없어 pip가 제거하지 못한다. vLLM 의존성이 더 새 PyJWT를 요구해 제거 단계에서 멈췄다.
- 고친 것: `pip install --ignore-installed PyJWT` → `pip install vllm` 순서로 재실행. 두 번째는 EXIT=0이었고 vllm 0.35.0 / torch 2.14.0+cu130이 CUDA(NVIDIA L4)를 잡았다.
- 배운 것: 템플릿 이미지에는 pip가 `--ignore-installed`로 덮어써야 하는 Debian 패키지가 있을 수 있다. 설치가 중간에 멈추면 그 전에 제거된 패키지가 있으니 `python -c 'import torch, triton'`으로 환경을 먼저 확인하고 이어서 설치한다.
