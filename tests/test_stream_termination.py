"""HTTP 200에서 스트림의 종료 방식만 바꿔 성공 통계의 표본을 검증한다."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import loadgen  # noqa: E402

TEXT = b'data: {"choices":[{"text":"a"}]}\n\n'
ERROR = b'data: {"error":{"message":"synthetic detail"}}\n\n'
DONE = b"data: [DONE]\n\n"


def run_streams(*streams, timeout=2):
    responses = iter(streams)
    server_errors = []

    class Server(HTTPServer):
        def handle_error(self, request, client_address):
            server_errors.append(sys.exc_info()[1])

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            stream = next(responses)
            if stream is None:  # 헤더도 보내지 않는다.
                self.wait_for_close()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if callable(stream):
                stream(self)
            else:
                self.wfile.write(stream)

        def wait_for_close(self):
            # 단일 서버 스레드가 연결 종료를 봐야 다음 요청이 처리된다.
            self.connection.settimeout(2)
            assert self.rfile.read(1) == b""

    with Server(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            row = loadgen.run(url, "mock", concurrency=1, num_prompts=len(streams),
                              input_words=1, max_tokens=4, timeout=timeout)
        finally:
            server.shutdown()
            thread.join()
    assert not server_errors
    json.dumps(row, allow_nan=False)
    return row


def test_only_done_without_error_counts_as_complete():
    row = run_streams(TEXT, TEXT + ERROR + DONE, TEXT + DONE)
    assert (row["completed"], row["failed"]) == (1, 2)
    assert row["errors"] == ["incomplete stream", "stream error"]
    assert row["ttft_samples"] == 1 and row["ttft_ms"]["mean"] is not None
    assert row["tpot_samples"] == 0
    assert row["tpot_ms"] == {"p50": None, "p95": None}
    assert row["output_throughput_tok_s"] > 0


@pytest.mark.parametrize(("stream", "reason"), [
    (TEXT * 2 + ERROR + DONE, "stream error"),
    (TEXT * 2, "incomplete stream"),
    (TEXT + b'data: {"error":{}}\n\n' + DONE, "stream error"),
    (TEXT + b'data: {"object":"error","message":"synthetic detail"}\n\n' + DONE, "stream error"),
    (TEXT + b'data: {"choices":[{"finish_reason":"error"}]}\n\n' + DONE, "stream error"),
    (TEXT + b"event: error\ndata: {}\n\n" + DONE, "stream error"),
    (ERROR, "stream error"),
    (DONE, "no tokens"),
])
def test_rejected_stream_contributes_no_latency_or_output(stream, reason):
    row = run_streams(stream)
    assert (row["completed"], row["failed"]) == (0, 1)
    assert row["errors"] == [reason]
    assert row["ttft_samples"] == row["tpot_samples"] == 0
    assert row["ttft_ms"] == {"p50": None, "p95": None, "p99": None, "mean": None}
    assert row["tpot_ms"] == {"p50": None, "p95": None}
    assert row["output_throughput_tok_s"] == 0


def test_success_survives_metadata_and_a_prior_failed_request():
    metadata = b': keep-alive\n\ndata: {"choices":[],"usage":{"completion_tokens":2}}\n\n'
    row = run_streams(TEXT * 2 + ERROR + DONE, TEXT * 2 + metadata + DONE)
    assert (row["completed"], row["failed"]) == (1, 1)
    assert row["ttft_samples"] == row["tpot_samples"] == 1
    assert row["tpot_ms"]["p50"] is not None


def stall_after(prefix):
    def send(handler):
        handler.wfile.write(prefix)
        handler.wait_for_close()
    return send


@pytest.mark.parametrize(("stalled", "phase"), [
    (None, "response headers"),
    (stall_after(b": heartbeat\n\n"), "first text"),
    (stall_after(TEXT * 2), "stream"),
])
def test_timeout_then_success(stalled, phase):
    row = run_streams(stalled, TEXT + DONE, timeout=0.25)
    assert (row["completed"], row["failed"]) == (1, 1)
    assert row["errors"] == [f"timeout: {phase}"]
    assert row["timeout_s"] == 0.25
    assert (row["ttft_samples"], row["tpot_samples"]) == (1, 0)
    assert row["tpot_ms"]["p95"] is None
    # 정상 텍스트 한 개만 분자에 남고, 시간 초과 대기도 분모에 남는다.
    assert row["duration_s"] >= 0.24
    assert row["output_throughput_tok_s"] * row["duration_s"] == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_timeout_rejected_before_dispatch(timeout):
    with pytest.raises(ValueError, match="timeout"):
        loadgen.run("unused", "mock", 1, 1, 1, 4, timeout=timeout)


@pytest.mark.parametrize("payload", [
    b'{"choices":[{"text":12}]}',
    b'{"choices":[{"text":true}]}',
    b'{"choices":[{"text":["a"]}]}',
    b'{"choices":[{"text":{"detail":"synthetic marker"}}]}',
    b'{"choices":"synthetic marker"}',
    b'{"choices":[1]}',
    b'{"detail":"synthetic marker\xff"}',
    b'{"broken":"synthetic marker"',
    b'[]',
])
def test_malformed_event_cannot_supply_text_or_echo_payload(payload):
    bad = b"data: " + payload + b"\n\n"
    row = run_streams(bad + DONE, TEXT + bad + DONE, TEXT + DONE)
    assert "synthetic marker" not in json.dumps(row)
    assert row["errors"] == ["invalid stream event"]
    assert (row["completed"], row["failed"]) == (1, 2)
    assert (row["ttft_samples"], row["tpot_samples"]) == (1, 0)
