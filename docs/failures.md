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

## F-003 (2026-12-20) HTTP 200으로 시작한 중단 요청이 지연 표본에 섞임

로컬 모의 서버에서 요청마다 `max_tokens=4`를 지정했다. 한 청크를 받은 뒤 연결이
끝나거나 서버가 오류를 알려도 기존 클라이언트는 첫 응답이 왔다는 이유로 성공을 기록했다.
짧게 끊긴 요청이 많으면 완료율이 부풀고 지연 비교도 왜곡된다.

성공 조건은 텍스트 청크가 한 개 이상이고 오류 없이 `[DONE]`을 받는 것이다.
`[DONE]` 전 EOF는 `incomplete stream`, 명시적 오류는 `stream error`로 구별한다.
서버의 오류 메시지는 집계에 넣지 않는다. 오류 뒤 `[DONE]`이 와도 실패로 남는다.

| 합성 입력 | 버전 | 성공 | 실패 | TTFT 표본 | TPOT 표본 |
| --- | --- | ---: | ---: | ---: | ---: |
| 한 청크 뒤 EOF, 오류 후 DONE, 정상 DONE 각 1건 | 351f542c | 3 | 0 | 3 | 0 |
| 같은 세 요청 | 수정 후 | 1 | 2 | 1 | 0 |
| 두 청크 뒤 오류 후 DONE 1건 | 351f542c | 1 | 0 | 1 | 1 |
| 같은 한 요청 | 수정 후 | 0 | 1 | 0 | 0 |

두 경우 모두 수정 후 TPOT p50과 p95는 JSON `null`이다. 실패 요청에서 받은 청크는
처리량의 분자에서 제외한다. 실행에 걸린 전체 시간은 분모에 남는다.

저장소 루트에서 다음 명령으로 재현한다.

```bash
python3 -m pytest -q tests/test_stream_termination.py
```

Python 3.12.16과 pytest 9.2.0에서 신규 검사 10건 중 9건이 수정 전에 실패했고,
수정 후 10건이 통과했다. AI가 구현하고 실행한 모의 검사다. 이 도구는 한 줄짜리
JSON 이벤트와 텍스트 청크 수를 사용한다. 실제 토큰 수, GPU 성능, 비용을 검증하지 않았다.
EOF 처리만 다시 `break`로 바꾸면 어떤 실패가 성공으로 바뀌는지 첫 검사로 확인할 수 있다.

## F-004 (2026-12-20) 시간 초과 후 다음 요청이 처리되는가

`loadgen.py`의 `--timeout`은 소켓 작업별 제한 시간(초, 기본 600)이다.
결과의 `timeout_s`를 맞춘 뒤 실패 단계를 비교한다. 주기적으로 데이터가 오면
첫 텍스트 없이도 제한 시간을 넘겨 기다릴 수 있다.

`15b413f3`에서도 후속 요청은 성공했지만 세 경우 모두 같은 TimeoutError가 남았다.
아래 검사는 단일 스레드 HTTP 서버가 클라이언트 연결 종료를 확인한 뒤에만
다음 요청을 처리한다. 각 행은 동시성 1, 제한 0.25초, 중단 1건과 정상 1건이다.

| 첫 요청이 멈춘 지점 | errors에 남는 값 | 후속 성공 | TTFT / TPOT 표본 수 |
| --- | --- | ---: | ---: |
| 헤더 전 | timeout: response headers | 1/1 | 1 / 0 |
| HTTP 200과 주석 한 줄 뒤 | timeout: first text | 1/1 | 1 / 0 |
| 텍스트 두 청크 뒤 | timeout: stream | 1/1 | 1 / 0 |

처리량에는 정상 응답의 한 청크만 더한다. 대기 시간은 전체 경과 시간에 포함한다.
오류 목록은 서로 다른 사유를 최대 5개 표시해 단계별 빈도를 알 수 없다.

```bash
python3 -m pytest -q tests/test_stream_termination.py -k timeout
```

AI가 Python 3.12.16과 pytest 9.2.0으로 실행한 로컬 모의 검사다.
연결·송신 중 시간 초과, vLLM 내부 슬롯 반환과 GPU 성능은 검증하지 않았다.

## F-005 (2026-12-20) 요청 수가 맞지 않는 실행 제외

실패율을 계산하기 전에 `completed + failed == num_prompts`를 확인한다.
`72a4e75e`에서 다음 두 명령은 모두 요청 3건, 성공 0건, 실패 0건을 출력했다.
첫 번째는 작업자가 없었고, 두 번째는 포트를 읽는 중 작업자가 종료됐다.

```bash
python3 scripts/loadgen.py --concurrency 0 --num-prompts 3
python3 scripts/loadgen.py --base-url http://127.0.0.1:99999 --concurrency 1 --num-prompts 3
```

이제 둘 다 요청을 보내기 전에 종료 코드 2로 끝나며 결과 행을 쓰지 않는다.
CLI의 `--num-prompts 0`은 기존처럼 동시성의 네 배를 뜻한다.
실행 중 작업자가 중단되면 확보한 결과 수와 계획한 수를 표시하고 해당 실행을 중단한다.
실제 통신 실패는 계속 실패 건수에 포함한다.

```bash
python3 -m pytest -q tests/test_harness.py -k 'invalid or missing_worker or records_failures'
```

AI가 Python 3.12.16과 pytest 9.2.0에서 합성 작업자 예외와 로컬 연결 실패를 검사했다.
결과가 1/3만 남은 실행을 허용하면 작업자 예외 검사가 실패한다.

## F-006 (2026-12-20) 숫자를 텍스트로 세거나 손상된 응답을 오류 목록에 남기는 경우

HTTP 200과 종료 표식이 있어도 `choices[].text`가 숫자·불리언·배열·객체면
해당 요청을 실패로 처리한다. 잘못된 UTF-8, JSON 및 선택지 구조도
`invalid stream event`로 기록한다. 통신 예외는 종류만 기록한다.

[모의 서버 검사](../tests/test_stream_termination.py)는 한 묶음에 세 요청을 넣는다.
첫째는 잘못된 이벤트만, 둘째는 정상 텍스트 한 개 뒤에 잘못된 이벤트를,
셋째는 정상 텍스트만 보낸다. 모두 끝에 `[DONE]`을 보낸다.

| 조건 | 버전 | 성공 / 실패 | TTFT / TPOT 표본 | 합성 오류 본문 노출 |
|---|---|---|---|---|
| text 값이 숫자 12 | d6bdb85c | 3 / 0 | 3 / 1 | 없음 |
| 같은 숫자 | 변경 후 | 1 / 2 | 1 / 0 | 없음 |
| 손상된 UTF-8 | d6bdb85c | 1 / 2 | 1 / 0 | 있음 |
| 같은 손상 | 변경 후 | 1 / 2 | 1 / 0 | 없음 |

## F-007 (2026-12-20) 서로 다른 길이의 실패와 지연을 한 요청으로 연결하기

`--details --input-words 2 8`을 주면 2단어와 8단어를 번갈아 전송한다.
실행마다 새 식별자를 만들고 요청 번호를 붙여 HTTP `X-Request-Id`로 전송한다.
응답 완료 순서가 바뀌어도 `requests`에는 배정 순서로 다음 정보가 남는다.

- `request_id`와 `input_words`로 서버가 관찰한 요청과 길이를 대조한다.
- `ok`와 `error`로 실패를 포함한 전체 요청 수를 확인한다.
- `ttft_ms`는 성공 시에만 남긴다. `e2e_ms`에는 실패까지 기다린 시간도 남긴다.

기본 실행은 요청별 기록과 ID 헤더를 만들지 않는다. 여러 입력 길이는 상세 기록과
함께 사용한다. [검사](../tests/test_request_details.py)는 로컬 서버가 첫 요청의
처리를 잠시 미뤄 두 번째 요청을 먼저 확인하게 한다. 동시성 2와 3에서 각각
6건을 보냈고 서버가 읽은 ID와 단어 수가 12건 모두 일치했다.

| 두 실행을 합친 합성 입력 | 전송 | 성공 | 실패 | TTFT 표본 |
|---|---:|---:|---|---:|
| 2단어 | 6 | 4 | HTTP 503 두 건 | 4 |
| 8단어 | 6 | 4 | 종료 표식 누락 두 건 | 4 |

저장소 루트에서 모의 HTTP로 재현한다.

```bash
python -m pytest -q tests/test_request_details.py tests/test_stream_termination.py -k 'malformed or request_details'
make test
make smoke
```

AI가 Python 3.12.16, pytest 9.2.0에서 신규 20건을 포함해 84건을 확인했다.
오류는 검사에서 의도적으로 발생시켰다. 길이는 합성 입력의 단어 수다.
과거 GPU 측정의 요청별 길이와 첫 응답 시간을 복원할 수 없다.
실제 토큰 수, 입력 길이의 성능 영향, 백엔드의 ID 전달과 취소 처리는 검증하지 않았다.
