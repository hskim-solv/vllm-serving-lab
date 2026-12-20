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


def run_streams(*streams):
    responses = iter(streams)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(next(responses))

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            row = loadgen.run(url, "mock", concurrency=1, num_prompts=len(streams),
                              input_words=1, max_tokens=4, timeout=2)
        finally:
            server.shutdown()
            thread.join()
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
