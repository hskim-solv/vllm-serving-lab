"""표5(TP=2·long-context) 요약 로직과 `bench/run_tp2.sh --dry-run` 검증.

GPU 없이 돌 수 있어야 한다: 실측 JSON 대신 손으로 만든 결과 파일을 넣고
계산·빈칸 처리·명령 생성만 본다.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import summarize_tp2  # noqa: E402


def write_combo(root: Path, tp: int, input_len: int, chunked: bool, rows: dict[int, dict], smi: str = "") -> Path:
    directory = root / f"tp{tp}_in{input_len}_cp{'on' if chunked else 'off'}"
    directory.mkdir(parents=True)
    (directory / "meta.json").write_text(
        json.dumps(
            {
                "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
                "tensor_parallel_size": tp,
                "input_len": input_len,
                "output_len": 128,
                "chunked_prefill": chunked,
                "max_model_len": 8448,
                "gpu_memory_utilization": 0.90,
                "concurrency": sorted(rows),
                "seed": 0,
            }
        ),
        encoding="utf-8",
    )
    for concurrency, record in rows.items():
        (directory / f"c{concurrency}.json").write_text(json.dumps(record), encoding="utf-8")
    if smi:
        (directory / "smi_after_load.txt").write_text(smi, encoding="utf-8")
    return directory


def test_parse_smi_memory_reads_each_gpu():
    snapshot = (
        "0, NVIDIA L4, 22111 MiB, 23034 MiB\n"
        "1, NVIDIA L4, 22050 MiB, 23034 MiB\n"
    )
    assert summarize_tp2.parse_smi_memory_mib(snapshot) == (22111, 22050)
    assert summarize_tp2.parse_smi_memory_mib("") == ()
    assert summarize_tp2.parse_smi_memory_mib(None) == ()


def test_scaling_efficiency_uses_measured_throughput_only():
    assert summarize_tp2.scaling_efficiency(1000.0, 1, 1800.0, 2) == pytest.approx(90.0)
    assert summarize_tp2.scaling_efficiency(1000.0, 1, 2000.0, 2) == pytest.approx(100.0)
    assert summarize_tp2.scaling_efficiency(1000.0, 1, 900.0, 2) == pytest.approx(45.0)
    with pytest.raises(ValueError):
        summarize_tp2.scaling_efficiency(0.0, 1, 1800.0, 2)
    with pytest.raises(ValueError):
        summarize_tp2.scaling_efficiency(1000.0, 0, 1800.0, 2)


def test_render_builds_tp_comparison_and_keeps_missing_values_blank(tmp_path):
    write_combo(
        tmp_path, 1, 512, True,
        {
            1: {"max_concurrency": 1, "completed": 4, "median_ttft_ms": 40.0,
                "p95_ttft_ms": 60.0, "median_tpot_ms": 10.0, "output_throughput": 120.0},
            8: {"max_concurrency": 8, "completed": 16, "median_ttft_ms": 90.0,
                "p95_ttft_ms": 180.0, "median_tpot_ms": 12.0, "output_throughput": 1000.0},
        },
        smi="0, NVIDIA L4, 22100 MiB, 23034 MiB\n",
    )
    write_combo(
        tmp_path, 2, 512, True,
        {
            1: {"max_concurrency": 1, "completed": 4, "median_ttft_ms": 30.0,
                "median_tpot_ms": 9.0, "output_throughput": 150.0},  # p95 없음
            8: {"max_concurrency": 8, "completed": 16, "median_ttft_ms": 55.0,
                "p95_ttft_ms": 120.0, "median_tpot_ms": 8.0, "output_throughput": 1800.0},
        },
        smi="0, NVIDIA L4, 12000 MiB, 23034 MiB\n1, NVIDIA L4, 11900 MiB, 23034 MiB\n",
    )

    table = summarize_tp2.render(summarize_tp2.load_combos(tmp_path))

    # 표5a: TP=2 행의 GPU당 처리량은 처리량/2, GPU 메모리는 두 장을 같이 적는다
    tp2_concurrency8 = "| 2 | 512 | on | 8 | 16 | 55.0 | 120.0 | 8.0 | 1800.0 | 900.0 | 12,000 / 11,900 |"
    assert tp2_concurrency8 in table
    # p95가 없는 칸은 비워 두고, 값을 지어내지 않는다
    assert "| 2 | 512 | on | 1 | 4 | 30.0 | — | 9.0 | 150.0 | 75.0 | 12,000 / 11,900 |" in table
    # 표5b: 같은 조건(TP1, TP2)이 있는 동시성 8만 비교한다
    assert "| 512 | on | 8 | 1000.0 | 1800.0 | 90% | 0.61 | 0.67 |" in table
    assert "확장 효율" in table


def test_render_without_baseline_says_so(tmp_path):
    write_combo(
        tmp_path, 2, 8192, False,
        {8: {"max_concurrency": 8, "completed": 16, "median_ttft_ms": 400.0,
             "p95_ttft_ms": 900.0, "median_tpot_ms": 20.0, "output_throughput": 800.0}},
    )
    table = summarize_tp2.render(summarize_tp2.load_combos(tmp_path))
    assert "| 2 | 8192 | off | 8 |" in table
    assert "TP1과 TP2를 같은 조건에서 모두 잰 칸이 없어" in table


def test_render_empty_directory(tmp_path):
    assert summarize_tp2.render(summarize_tp2.load_combos(tmp_path)).startswith("결과 없음")


def test_dry_run_lists_every_combination_without_starting_anything(tmp_path):
    out = tmp_path / "tp2-out"
    finished = subprocess.run(
        ["bash", str(ROOT / "bench" / "run_tp2.sh"), "--dry-run", str(out)],
        capture_output=True, text=True, check=True, cwd=ROOT,
    )
    text = finished.stdout
    assert "--tensor-parallel-size 1" in text
    assert "--tensor-parallel-size 2" in text
    assert "--enable-chunked-prefill" in text
    assert "--no-enable-chunked-prefill" in text
    assert "--random-input-len 8192" in text
    assert "--max-model-len 8448" in text
    assert "dry run: 아무것도 실행하지 않았다" in text
    assert not out.exists()  # dry-run은 폴더도 만들지 않는다


def test_dry_run_respects_env_subset(tmp_path):
    finished = subprocess.run(
        ["bash", str(ROOT / "bench" / "run_tp2.sh"), "--dry-run", str(tmp_path / "o")],
        capture_output=True, text=True, check=True, cwd=ROOT,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin",
             "TP_LIST": "2", "INPUT_LEN_LIST": "8192", "CHUNKED_LIST": "off",
             "CONCURRENCY": "4"},
    )
    text = finished.stdout
    assert "--tensor-parallel-size 1" not in text
    assert "--enable-chunked-prefill " not in text
    assert "--random-input-len 512" not in text
    assert "--max-concurrency 4" in text
