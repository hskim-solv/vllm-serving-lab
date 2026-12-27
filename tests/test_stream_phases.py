import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import loadgen  # noqa: E402
import mock_server  # noqa: E402
import summarize  # noqa: E402


@pytest.mark.parametrize("success", [False, True])
def test_cli_and_summary_without_usage(success, tmp_path, monkeypatch, capsys):
    path = tmp_path / "load.json"
    monkeypatch.setattr(loadgen, "one_request", lambda *a: loadgen.ReqResult(success, .125, .13))
    monkeypatch.setattr(sys, "argv", ["loadgen", "--out", str(path), "--concurrency", "1",
                                      "--num-prompts", "1"])
    loadgen.main()
    row = json.loads(capsys.readouterr().out)
    assert [row] == json.loads(path.read_text())
    json.dumps(row, allow_nan=False)
    assert row["output_throughput_tok_s"] is row["tpot_ms"]["p50"] is None
    assert row["ttft_ms"]["p99"] == (125 if success else None)
    md = summarize.to_markdown(summarize.load([str(path)]))
    assert "loadgen" in md and "None" not in md
    assert ("125.0" in md) == success


def test_do_not_mix_harness_and_official_results(tmp_path):
    (tmp_path / "a.json").write_text('[{"concurrency":1,"completed":0}]')
    (tmp_path / "b.json").write_text('{"max_concurrency":1,"completed":1}')
    with pytest.raises(ValueError, match="loadgen"):
        summarize.load([str(p) for p in tmp_path.glob("*.json")])


def test_request_times_are_ordered_and_add_up():
    server = mock_server.serve(0, 5, 1)
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        row = loadgen.run(url, "m", 3, 8, 2, 2, timings=True)
    finally:
        server.shutdown()
        server.server_close()
    samples = row["timings_ms"]
    assert [r["id"] for r in samples] == list(range(8))
    for r in samples:
        assert r["ok"] and r["start"] >= 0
        assert min(r[k] for k in ("connect", "send", "headers", "first_text")) >= 0
        total = sum(r[k] for k in ("connect", "send", "headers", "first_text"))
        assert total == pytest.approx(r["ttft"], abs=.003)
    assert row["ttft_ms"]["p99"] == pytest.approx(
        loadgen.pct([r["ttft"] for r in samples], 99), abs=.01)


def test_header_delay_is_not_counted_as_connection(monkeypatch):
    # A deterministic clock catches phase swaps which would preserve total TTFT.
    from io import BytesIO
    from types import SimpleNamespace

    response = BytesIO(b'data: {"choices":[{"text":"word"}]}\n\ndata: [DONE]\n\n')
    response.status = 200
    conn = SimpleNamespace(connect=lambda: None, request=lambda *args: None,
                           getresponse=lambda: response, close=lambda: None)
    monkeypatch.setattr(loadgen.http.client, "HTTPConnection", lambda *a, **kw: conn)
    ticks = iter([0, .01, .03, .43, .51, .52])
    monkeypatch.setattr(loadgen, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    row = loadgen.one_request("http://localhost", "m", "hello", 1, 5)
    assert row.ok and row.out_tokens is None
    assert row.phases == pytest.approx((.01, .02, .40, .08))
    assert row.ttft_s == pytest.approx(.51)
