import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import loadgen  # noqa: E402


def feed(monkeypatch, chunks, *, done=True):
    data = b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks)
    stream = io.BytesIO(data + (b"data: [DONE]\n\n" if done else b""))
    stream.status = 200

    class FakeConnection:
        def __init__(self, *args, **kwargs):
            pass

        def connect(self):
            pass

        def request(self, method, path, body, headers):
            self.body = json.loads(body)

        def getresponse(self):
            return stream

        def close(self):
            pass

    monkeypatch.setattr(loadgen.http.client, "HTTPConnection", FakeConnection)
    return loadgen.one_request("http://localhost", "model", "prompt", 10, 1)


TEXT = {"choices": [{"text": "many tokens here"}]}


def test_one_chunk_can_contain_multiple_tokens(monkeypatch):
    result = feed(monkeypatch, [TEXT, {"choices": [], "usage": {"completion_tokens": 4}}])
    assert result.ok and result.out_tokens == 4 and result.text_chunks == 1


def test_text_without_usage_is_not_a_token_measurement(monkeypatch):
    result = feed(monkeypatch, [TEXT, TEXT])
    assert result.ok and result.out_tokens is None and result.text_chunks == 2


@pytest.mark.parametrize("value", [True, -1, 0, 3.5, "3", 11])
def test_invalid_final_usage_does_not_become_an_estimate(monkeypatch, value):
    result = feed(monkeypatch, [TEXT, {"usage": {"completion_tokens": value}}])
    assert not result.ok


def test_interrupted_response(monkeypatch):
    assert not feed(monkeypatch, [TEXT], done=False).ok


def test_mixed_coverage_disables_batch_token_rate(monkeypatch):
    results = iter([loadgen.ReqResult(True, 0.1, 0.3, 2),
                    loadgen.ReqResult(True, 0.1, 0.3, None)])
    monkeypatch.setattr(loadgen, "one_request", lambda *a: next(results))
    row = loadgen.run("http://localhost", "model", 1, 2, 8, 10)
    assert row["usage_covered"] == 1
    assert row["output_throughput_tok_s"] is None
    assert row["tpot_ms"]["p50"] is None


def test_failed_batch_serializes_as_json(monkeypatch):
    monkeypatch.setattr(loadgen, "one_request", lambda *a: loadgen.ReqResult(False))
    row = loadgen.run("http://localhost", "model", 1, 2, 8, 10)
    assert row["failed"] == 2
    json.dumps(row, allow_nan=False)
