#!/usr/bin/env python3
"""GPU 없이 하니스를 검증하기 위한 가짜 OpenAI 호환 스트리밍 서버.

/v1/completions 에 stream=true 로 오면 SSE 청크를 일정 간격으로 보낸다.
첫 토큰 지연(--ttft-ms)과 토큰 간 간격(--itl-ms)을 고정해 두면
loadgen이 그 값을 제대로 재는지 테스트할 수 있다. 성능 수치가 아니다.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_handler(ttft_ms: float, itl_ms: float):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # 조용히
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/completions":
                self.send_error(404)
                return
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
            max_tokens = int(body.get("max_tokens", 16))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def chunk(data: bytes):
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            time.sleep(ttft_ms / 1000)
            for i in range(max_tokens):
                if i:
                    time.sleep(itl_ms / 1000)
                ev = {"choices": [{"index": 0, "text": " tok"}]}
                chunk(f"data: {json.dumps(ev)}\n\n".encode())
            if (body.get("stream_options") or {}).get("include_usage"):
                # The mock emits one synthetic token per chunk by construction.
                event = {"choices": [], "usage": {"completion_tokens": max_tokens}}
                chunk(f"data: {json.dumps(event)}\n\n".encode())
            chunk(b"data: [DONE]\n\n")
            chunk(b"")

    return H


class _Server(ThreadingHTTPServer):
    # 기본 listen 대기열(5)이면 동시성 16에서 SYN 재전송(약 1초)이 생겨
    # TTFT P99가 가짜로 튄다. docs/failures.md F-001 참고.
    request_queue_size = 256
    daemon_threads = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # No thread per connection. Keep headroom above the default 64 clients.
        self._workers = ThreadPoolExecutor(max_workers=128, thread_name_prefix="mock-sse")

    def process_request(self, request, client_address):
        request.settimeout(5)
        self._workers.submit(self.process_request_thread, request, client_address)

    def server_close(self):
        super().server_close()
        if hasattr(self, "_workers"):
            self._workers.shutdown(wait=True)

    def handle_error(self, request, client_address):  # 클라이언트 끊김 소음 억제
        pass


def serve(port: int, ttft_ms: float, itl_ms: float) -> ThreadingHTTPServer:
    srv = _Server(("127.0.0.1", port), make_handler(ttft_ms, itl_ms))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--ttft-ms", type=float, default=50)
    p.add_argument("--itl-ms", type=float, default=10)
    a = p.parse_args()
    s = serve(a.port, a.ttft_ms, a.itl_ms)
    print(f"mock server on :{a.port} (ttft={a.ttft_ms}ms, itl={a.itl_ms}ms)")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        s.shutdown()
        s.server_close()
