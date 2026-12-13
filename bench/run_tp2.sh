#!/usr/bin/env bash
# 표5: GPU 1장 vs 2장(tensor parallel) × 입력 길이(512 / 8192) × chunked prefill(on/off) 비교.
#
#   사용법: bash bench/run_tp2.sh [결과폴더] [--dry-run]
#   GPU 없이 명령만 확인: bash bench/run_tp2.sh --dry-run
#
# TP=2 조합은 GPU 2장이 붙은 인스턴스에서만 뜬다. 1장에서 TP_LIST=2로 돌리면
# 서버가 죽고 그 조합만 failures.txt에 남고 다음 조합으로 넘어간다.
#
# 조합마다 서버를 새로 띄운다(표1과 같은 이유: prefix cache·KV 블록이 다음 run으로
# 넘어가면 처리량이 실제보다 높게 나온다).
#
# 남기는 것 (조합 폴더 = tp<TP>_in<입력>_cp<on|off>/)
#   meta.json          이 조합의 설정(TP, 입력 길이, chunked prefill, 동시성 목록)
#   env.txt            GPU 이름·드라이버·vLLM/torch 버전
#   smi_before.txt     기동 전 GPU별 메모리
#   smi_after_load.txt 기동 후 GPU별 메모리 (TP=2면 GPU 2장 각각)
#   server.log         서버 로그, kv_cache_lines.txt는 그중 KV 캐시 줄만
#   c<동시성>.json     vllm bench serve --save-result 결과
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.90}"
# 8k 입력(8192토큰) + 출력 128토큰을 한 시퀀스에 담아야 해서 max-model-len은 8k보다 조금 크다.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8448}"
TP_LIST="${TP_LIST:-1 2}"
INPUT_LEN_LIST="${INPUT_LEN_LIST:-512 8192}"
CHUNKED_LIST="${CHUNKED_LIST:-on off}"
CONCURRENCY="${CONCURRENCY:-1 8 32}"
OUTPUT_LEN="${OUTPUT_LEN:-128}"
PROMPTS_PER_LEVEL="${PROMPTS_PER_LEVEL:-2}"   # 동시성 × 이 값만큼 요청(long-context는 비싸서 2)
SEED="${SEED:-0}"
SMI_QUERY="index,name,memory.used,memory.total"

DRY_RUN=0
OUT=""
for arg in "$@"; do
  case "$arg" in
    --dry-run|-n) DRY_RUN=1 ;;
    -*) echo "알 수 없는 옵션: $arg" >&2; exit 2 ;;
    *) OUT="$arg" ;;
  esac
done
OUT="${OUT:-results/tp2/$(date +%Y%m%d-%H%M)}"

say() { printf '%s\n' "$*"; }

serve_argv() {  # $1=TP $2=chunked(on|off) → 공백으로 구분된 명령
  local tp="$1" chunked="$2" argv
  argv="vllm serve $MODEL --port $PORT --tensor-parallel-size $tp"
  argv="$argv --gpu-memory-utilization $GPU_UTIL --max-model-len $MAX_MODEL_LEN"
  # chunked prefill은 최근 vLLM에서 기본 on이다. on/off를 명시해 버전이 바뀌어도
  # 두 칸의 의미가 같게 유지한다(vLLM 0.10 기준 --enable/--no-enable-chunked-prefill).
  if [[ "$chunked" == "on" ]]; then
    argv="$argv --enable-chunked-prefill"
  else
    argv="$argv --no-enable-chunked-prefill"
  fi
  printf '%s' "$argv"
}

bench_argv() {  # $1=입력길이 $2=동시성 $3=결과폴더 → 공백으로 구분된 명령
  local input_len="$1" c="$2" dir="$3" n
  n=$(( c * PROMPTS_PER_LEVEL ))
  printf 'vllm bench serve --model %s --port %s --dataset-name random --random-input-len %s --random-output-len %s --num-prompts %s --max-concurrency %s --request-rate inf --ignore-eos --seed %s --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95 --save-result --result-dir %s --result-filename c%s.json' \
    "$MODEL" "$PORT" "$input_len" "$OUTPUT_LEN" "$n" "$c" "$SEED" "$dir" "$c"
}

write_meta() {  # $1=폴더 $2=TP $3=입력길이 $4=chunked $5=시작시각
  local dir="$1" tp="$2" input_len="$3" chunked="$4" started="$5" cps
  if [[ "$chunked" == "on" ]]; then cps=true; else cps=false; fi
  cat >"$dir/meta.json" <<JSON
{
  "model": "$MODEL",
  "tensor_parallel_size": $tp,
  "input_len": $input_len,
  "output_len": $OUTPUT_LEN,
  "chunked_prefill": $cps,
  "max_model_len": $MAX_MODEL_LEN,
  "gpu_memory_utilization": $GPU_UTIL,
  "concurrency": [$(printf '%s' "$CONCURRENCY" | tr ' ' ',')],
  "prompts_per_level": $PROMPTS_PER_LEVEL,
  "seed": $SEED,
  "started_at": "$started"
}
JSON
}

run_combo() {  # $1=폴더 $2=TP $3=입력길이 $4=chunked
  local dir="$1" tp="$2" input_len="$3" chunked="$4"
  local served bench server_pid health_ok=0
  mkdir -p "$dir"
  write_meta "$dir" "$tp" "$input_len" "$chunked" "$(date -Iseconds)"
  {
    echo "date: $(date -Iseconds)"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
    python3 -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)" || true
    echo "model: $MODEL | tensor_parallel_size: $tp | gpu_util: $GPU_UTIL | max_model_len: $MAX_MODEL_LEN"
    echo "input_len: $input_len | output_len: $OUTPUT_LEN | chunked_prefill: $chunked | seed: $SEED"
  } | tee "$dir/env.txt"
  nvidia-smi --query-gpu="$SMI_QUERY" --format=csv,noheader >"$dir/smi_before.txt" || true

  served="$(serve_argv "$tp" "$chunked")"
  say "  serve: $served"
  $served >"$dir/server.log" 2>&1 &
  server_pid=$!
  trap 'kill '"$server_pid"' 2>/dev/null || true' EXIT

  say "  서버 준비 대기..."
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then health_ok=1; break; fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
      tail -n 20 "$dir/server.log" >&2 || true
      break
    fi
    sleep 2
  done
  if [[ "$health_ok" != "1" ]]; then
    say "  실패: 6분 안에 /health가 200을 주지 않음 ($dir/server.log)"
    kill "$server_pid" 2>/dev/null || true
    trap - EXIT
    return 1
  fi

  nvidia-smi --query-gpu="$SMI_QUERY" --format=csv,noheader >"$dir/smi_after_load.txt" || true
  grep -iE "KV cache|GPU blocks|maximum concurrency" "$dir/server.log" >"$dir/kv_cache_lines.txt" || true

  # 예열 1회(결과 저장 안 함)
  vllm bench serve --model "$MODEL" --port "$PORT" --dataset-name random \
    --random-input-len "$input_len" --random-output-len "$OUTPUT_LEN" \
    --num-prompts 2 --max-concurrency 1 --ignore-eos --seed "$SEED" >/dev/null

  local c
  for c in $CONCURRENCY; do
    bench="$(bench_argv "$input_len" "$c" "$dir")"
    say "   bench: $bench"
    $bench | tee "$dir/c${c}.txt"
  done

  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  trap - EXIT
  return 0
}

say "결과 폴더: $OUT"
say "조합: TP=${TP_LIST} × 입력=${INPUT_LEN_LIST} × chunked prefill=${CHUNKED_LIST} × 동시성=${CONCURRENCY}"
say "TP 조합 수: $(for tp in $TP_LIST; do for i in $INPUT_LEN_LIST; do for cp in $CHUNKED_LIST; do echo "$tp/$i/$cp"; done; done; done | wc -l)"

if (( DRY_RUN )); then
  for tp in $TP_LIST; do
    for input_len in $INPUT_LEN_LIST; do
      for chunked in $CHUNKED_LIST; do
        dir="$OUT/tp${tp}_in${input_len}_cp${chunked}"
        say ""
        say "== $dir"
        say "[dry-run] mkdir -p $dir"
        say "[dry-run] $(serve_argv "$tp" "$chunked") > $dir/server.log 2>&1 &"
        say "[dry-run] nvidia-smi --query-gpu=$SMI_QUERY --format=csv,noheader > $dir/smi_after_load.txt"
        for c in $CONCURRENCY; do
          say "[dry-run] $(bench_argv "$input_len" "$c" "$dir")"
        done
      done
    done
  done
  say ""
  say "dry run: 아무것도 실행하지 않았다"
  exit 0
fi

mkdir -p "$OUT"
failed=0
for tp in $TP_LIST; do
  for input_len in $INPUT_LEN_LIST; do
    for chunked in $CHUNKED_LIST; do
      dir="$OUT/tp${tp}_in${input_len}_cp${chunked}"
      say ""
      say "== $dir"
      if ! run_combo "$dir" "$tp" "$input_len" "$chunked"; then
        failed=$(( failed + 1 ))
        echo "tp=$tp input_len=$input_len chunked=$chunked dir=$dir" >>"$OUT/failures.txt"
      fi
    done
  done
done

python3 scripts/summarize_tp2.py "$OUT" | tee "$OUT/table5.md"
say ""
say "끝: 실패 $failed 조합. 실패는 $OUT/failures.txt, 표는 $OUT/table5.md"
