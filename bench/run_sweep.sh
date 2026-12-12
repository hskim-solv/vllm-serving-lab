#!/usr/bin/env bash
# 표1: 동시성 스윕. GPU 인스턴스(RunPod 등) 안에서 실행한다.
#   사용법: bash bench/run_sweep.sh [결과폴더]
# 환경변수로 바꿀 수 있는 값은 아래 기본값 참고.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
CONCURRENCY="${CONCURRENCY:-1 4 16 64}"
INPUT_LEN="${INPUT_LEN:-512}"
OUTPUT_LEN="${OUTPUT_LEN:-128}"
PROMPTS_PER_LEVEL="${PROMPTS_PER_LEVEL:-4}"   # 동시성 × 이 값만큼 요청
SEED="${SEED:-0}"
OUT="${1:-results/table1/$(date +%Y%m%d-%H%M)}"
mkdir -p "$OUT"

# 환경 기록: 나중에 표 옆에 그대로 붙인다.
{
  echo "date: $(date -Iseconds)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
  python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)" || true
  echo "model: $MODEL | gpu_util: $GPU_UTIL | max_model_len: $MAX_MODEL_LEN"
  echo "input_len: $INPUT_LEN | output_len: $OUTPUT_LEN | seed: $SEED"
} | tee "$OUT/env.txt"

vllm serve "$MODEL" --port "$PORT" \
  --gpu-memory-utilization "$GPU_UTIL" --max-model-len "$MAX_MODEL_LEN" \
  >"$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

echo "서버 준비 대기..."
for _ in $(seq 1 180); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "서버가 죽었음. $OUT/server.log 확인"; exit 1; }
  sleep 2
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "6분 안에 안 뜸"; exit 1; }
grep -iE "KV cache|GPU blocks|maximum concurrency" "$OUT/server.log" | tee "$OUT/kv_cache_lines.txt" || true

# 예열 1회(결과 저장 안 함)
vllm bench serve --model "$MODEL" --port "$PORT" --dataset-name random \
  --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" \
  --num-prompts 4 --max-concurrency 1 --ignore-eos --seed "$SEED" >/dev/null

for C in $CONCURRENCY; do
  N=$(( C * PROMPTS_PER_LEVEL ))
  echo "== 동시성 $C, 요청 $N =="
  vllm bench serve --model "$MODEL" --port "$PORT" --dataset-name random \
    --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" \
    --num-prompts "$N" --max-concurrency "$C" --request-rate inf \
    --ignore-eos --seed "$SEED" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --save-result --result-dir "$OUT" --result-filename "c${C}.json" \
    | tee "$OUT/c${C}.txt"
done

python scripts/summarize.py "$OUT/c*.json" --title "표1 동시성 스윕 ($(head -2 "$OUT/env.txt" | tail -1))" | tee "$OUT/table1.md"
