import json
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import kv_calc  # noqa: E402
import loadgen  # noqa: E402
import mock_server  # noqa: E402
import summarize  # noqa: E402


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_kv_bytes_per_token_qwen25_7b():
    # 2(K,V) × 28층 × 4 KV헤드 × 128 차원 × 2바이트
    assert kv_calc.kv_bytes_per_token(kv_calc.QWEN25_7B_AWQ) == 57_344
    assert kv_calc.kv_bytes_per_token(kv_calc.QWEN25_7B_AWQ, kv_dtype_bytes=1) == 28_672


def test_kv_budget_never_negative():
    budget = kv_calc.kv_budget_bytes(4, 0.9, kv_calc.QWEN25_7B_AWQ.weight_bytes, 1.0)
    assert budget < 0
    assert kv_calc.max_tokens_in_kv(budget, 57_344) == 0


def test_pct_interpolates():
    assert loadgen.pct([1, 2, 3, 4], 50) == 2.5
    assert loadgen.pct([5], 99) == 5


@pytest.fixture(scope="module")
def mock():
    port = free_port()
    srv = mock_server.serve(port, ttft_ms=80, itl_ms=5)
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()


def test_loadgen_measures_mock_latency(mock):
    row = loadgen.run(mock, "m", concurrency=4, num_prompts=8, input_words=8, max_tokens=10)
    assert row["completed"] == 8 and row["failed"] == 0
    # 서버가 80ms 뒤 첫 토큰을 보내므로 TTFT는 그 근처여야 한다
    assert 75 <= row["ttft_ms"]["p50"] <= 200
    # 토큰 간 5ms
    assert 4 <= row["tpot_ms"]["p50"] <= 30
    assert row["output_throughput_tok_s"] > 0
    assert row["ttft_samples"] == row["tpot_samples"] == 8


def test_loadgen_records_failures():
    row = loadgen.run(f"http://127.0.0.1:{free_port()}", "m", 2, 2, 4, 4, timeout=2)
    assert row["completed"] == 0 and row["failed"] == 2 and row["errors"]
    json.dumps(row, allow_nan=False)
    assert row["ttft_samples"] == row["tpot_samples"] == 0
    assert row["ttft_ms"] == {"p50": None, "p95": None, "p99": None, "mean": None}
    assert row["tpot_ms"] == {"p50": None, "p95": None}


def test_single_chunk_cli_keeps_ttft_without_tpot(mock, tmp_path, monkeypatch, capsys):
    output = tmp_path / "rows.json"
    monkeypatch.setattr(sys, "argv", [
        "loadgen.py", "--base-url", mock, "--concurrency", "2",
        "--num-prompts", "2", "--max-tokens", "1", "--timeout", "2.5", "--out", str(output),
    ])
    loadgen.main()
    row = json.loads(capsys.readouterr().out)
    json.dumps(row, allow_nan=False)
    assert json.loads(output.read_text()) == [row]
    assert row["timeout_s"] == 2.5
    assert row["completed"] == row["ttft_samples"] == 2
    assert row["ttft_ms"]["p95"] > 0
    assert row["tpot_samples"] == 0
    assert row["tpot_ms"] == {"p50": None, "p95": None}


def test_mixed_latency_denominators(monkeypatch):
    replies = iter([
        loadgen.ReqResult(True, 0.01, 0.03, 3),
        loadgen.ReqResult(True, 0.03, 0.03, 1),
        loadgen.ReqResult(False, error="timeout"),
    ])
    monkeypatch.setattr(loadgen, "one_request", lambda *args: next(replies))
    row = loadgen.run("unused", "m", 1, 3, 4, 3)
    assert (row["completed"], row["failed"]) == (2, 1)
    assert (row["ttft_samples"], row["tpot_samples"]) == (2, 1)
    assert row["ttft_ms"]["mean"] == 20
    assert row["tpot_ms"] == {"p50": 10, "p95": 10}


def test_summarize_never_invents_values(tmp_path):
    (tmp_path / "c1.json").write_text(json.dumps(
        {"max_concurrency": 1, "completed": 4, "median_ttft_ms": 41.23,
         "p99_ttft_ms": 55.0, "output_throughput": 210.5}))
    (tmp_path / "c16.json").write_text(json.dumps(
        {"max_concurrency": 16, "completed": 64, "median_ttft_ms": 120.0}))
    md = summarize.to_markdown(summarize.load(sorted(map(str, tmp_path.glob("*.json")))))
    lines = md.splitlines()
    assert lines[2].startswith("| 1 |") and lines[3].startswith("| 16 |")
    assert "41.2" in lines[2] and "—" in lines[3]
    assert "비어 있는 칸" in md


def test_p99_ttft_not_inflated_by_listen_backlog(mock):
    # F-001 회귀 테스트: 연결이 몰려도 하니스 자체가 1초짜리 꼬리를 만들면 안 된다
    row = loadgen.run(mock, "m", concurrency=32, num_prompts=128, input_words=8, max_tokens=4)
    assert row["failed"] == 0
    assert row["ttft_ms"]["p99"] < 500


def test_run_sweep_dry_run_lists_commands_without_touching_anything(tmp_path):
    """GPU 없는 곳에서도 표1 스윕 명령을 확인할 수 있어야 한다."""
    import subprocess

    out = tmp_path / "table1"
    finished = subprocess.run(
        ["bash", str(ROOT / "bench" / "run_sweep.sh"), "--dry-run", str(out)],
        capture_output=True, text=True, check=True, cwd=ROOT,
    )
    text = finished.stdout
    assert "vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ" in text
    assert "--max-model-len 4096" in text
    assert "--metric-percentiles 50,95,99" in text
    assert "c64.json" in text
    assert "dry run: 아무것도 실행하지 않았다" in text
    assert not out.exists()


@pytest.mark.parametrize("args", [
    ["--concurrency", "1", "0"],
    ["--concurrency", "-1"],
    ["--num-prompts", "-3"],
    ["--base-url", "http://127.0.0.1:99999"],
])
def test_invalid_sweep_never_dispatches(args, tmp_path, monkeypatch, capsys):
    output = tmp_path / "invalid.json"
    monkeypatch.setattr(sys, "argv", ["loadgen.py", "--out", str(output), *args])
    monkeypatch.setattr(loadgen, "run", lambda *a: pytest.fail("invalid sweep started"))
    with pytest.raises(SystemExit) as exit_info:
        loadgen.main()
    assert exit_info.value.code == 2
    assert not output.exists() and not capsys.readouterr().out


@pytest.mark.parametrize(("concurrency", "count"), [(0, 3), (-1, 3), (1, 0), (1, -3)])
def test_invalid_run_counts(concurrency, count):
    with pytest.raises(ValueError):
        loadgen.run("unused", "m", concurrency, count, 1, 1)


def test_missing_worker_result_aborts_run(monkeypatch):
    replies = iter([loadgen.ReqResult(True, 0.01, 0.02, 2)])

    def broken(*args):
        return next(replies)  # 두 번째 요청에서 작업자 예외

    monkeypatch.setattr(loadgen, "one_request", broken)
    with pytest.raises(RuntimeError, match="1/3") as error:
        loadgen.run("unused", "m", 1, 3, 1, 2)
    assert isinstance(error.value.__cause__, StopIteration)
