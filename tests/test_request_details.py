"""Exercise opt-in request records on a loopback server with mixed outcomes."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import loadgen  # noqa: E402


def test_join_by_id_across_mixed_lengths_and_failures(monkeypatch, tmp_path, capsys):
    observed = {}
    second_seen = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            request_id = self.headers["X-Request-Id"]
            size = len(body["prompt"].split())
            index = int(request_id.rsplit("-", 1)[1])
            if index == 0:
                assert second_seen.wait(3)
            observed[request_id] = size
            if index == 1:
                second_seen.set()
            if index == 2:
                self.send_error(503, "private marker")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"text":"private marker"}]}\n\n')
            if index != 3:
                self.wfile.write(b"data: [DONE]\n\n")

    path = tmp_path / "rows.json"
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            monkeypatch.setattr(sys, "argv", [
                "loadgen.py", "--base-url", f"http://127.0.0.1:{server.server_port}",
                "--concurrency", "2", "3", "--num-prompts", "6",
                "--input-words", "2", "8", "--details", "--out", str(path),
            ])
            loadgen.main()
        finally:
            server.shutdown()
            thread.join()

    raw = path.read_text()
    assert "private marker" not in raw and "hello" not in raw
    rows = json.loads(raw)
    assert rows == [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(observed) == 12
    for row in rows:
        records = row["requests"]
        assert len(records) == row["num_prompts"] == 6
        assert [r["input_words"] for r in records] == [2, 8] * 3
        assert [r["error"] for r in records] == [None, None, "HTTP 503", "incomplete stream", None, None]
        assert row["failed"] == 2 and row["completed"] == row["ttft_samples"] == 4
        for record in records:
            assert observed.pop(record["request_id"]) == record["input_words"]
            assert record["ok"] == (record["error"] is None) == (record["ttft_ms"] is not None)
            if record["ok"]:
                assert 0 <= record["ttft_ms"] <= record["e2e_ms"]
    assert observed == {}


def test_aggregate_only_by_default(monkeypatch):
    monkeypatch.setattr(loadgen, "one_request", lambda *args: loadgen.ReqResult(True, 0.1, 0.2, 2))
    assert "requests" not in loadgen.run("unused", "mock", 1, 1, 2, 3)


@pytest.mark.parametrize("lengths", [0, -1, True, [], [2, 0], [2, "8"]])
def test_invalid_lengths_before_dispatch(monkeypatch, lengths):
    monkeypatch.setattr(loadgen, "one_request", lambda *args: pytest.fail("unexpected dispatch"))
    with pytest.raises(ValueError, match="input_words"):
        loadgen.run("unused", "mock", 1, 2, lengths, 3, details=True)


@pytest.mark.parametrize("args", [
    ["--input-words", "2", "8"],
    ["--input-words", "2", "0", "--details"],
])
def test_invalid_length_cli_writes_nothing(args, tmp_path, monkeypatch, capsys):
    target = tmp_path / "rows.json"
    monkeypatch.setattr(sys, "argv", ["loadgen.py", "--out", str(target), *args])
    monkeypatch.setattr(loadgen, "run", lambda *a, **kw: pytest.fail("unexpected dispatch"))
    with pytest.raises(SystemExit) as error:
        loadgen.main()
    assert error.value.code == 2
    assert not target.exists() and not capsys.readouterr().out


def test_transport_error_does_not_preserve_raw_message(monkeypatch):
    def bad_response(*args, **kwargs):
        raise loadgen.http.client.BadStatusLine("private marker")

    monkeypatch.setattr(loadgen.http.client.HTTPConnection, "request", bad_response)
    row = loadgen.run("http://127.0.0.1", "mock", 1, 2, [2, 8], 3, details=True)
    assert "private marker" not in json.dumps(row)
    assert row["errors"] == ["BadStatusLine"]
    assert row["failed"] == 2
    assert all(r["error"] == "BadStatusLine" and r["ttft_ms"] is None for r in row["requests"])
