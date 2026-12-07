#!/usr/bin/env bash
set -euo pipefail

WORK_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -z "${SGLANG_ADMIN_API_KEY:-}" && -s "$WORK_DIR/.sglang-admin-key" ]]; then
  SGLANG_ADMIN_API_KEY=$(<"$WORK_DIR/.sglang-admin-key")
fi
: "${SGLANG_ADMIN_API_KEY:?Restart launch_glm5.3_blockscale.sh to create the shared key, or export the same nonempty SGLANG_ADMIN_API_KEY used by the server.}"
export SGLANG_ADMIN_API_KEY

model="${BENCH_MODEL:-/models/GLM-5.3}"
input_tokens="${INPUT_TOKENS:-32768}"
output_tokens="${OUTPUT_TOKENS:-20}"
num_prompts="${NUM_PROMPTS:-32}"
max_concurrency="${MAX_CONCURRENCY:-8}"
warmup_requests="${WARMUP_REQUESTS:-8}"
dataset_name="${DATASET_NAME:-random}"
host="${BENCH_HOST:-127.0.0.1}"
port="${BENCH_PORT:-30001}"
profile_log_file="${PROFILE_LOG_FILE:-logs/pure_text_profile.log}"

# This read-only check catches a server that was started before the key was set.
server_info=$(curl -fsS --connect-timeout 5 --max-time 15 \
    "http://${host}:${port}/server_info")
if ! jq -e '.admin_api_key != null and .admin_api_key != ""' <<< "$server_info" >/dev/null; then
  echo "The server on ${host}:${port} has no admin key. Stop it and restart the updated launch_glm5.3_blockscale.sh before profiling." >&2
  exit 1
fi
unset server_info
mkdir -p "$(dirname "$profile_log_file")"

export SGLANG_TORCH_PROFILER_DIR="${SGLANG_TORCH_PROFILER_DIR:-./logs/sglang_profile_glm53_res}"
export SGLANG_PROFILE_WITH_STACK=1
export SGLANG_PROFILE_RECORD_SHAPES=1
echo "server: http://${host}:${port}"
echo "bench model: ${model}"
echo "input tokens: ${input_tokens}"
echo "output tokens: ${output_tokens}"
echo "max concurrency: ${max_concurrency}"
echo "num prompts: ${num_prompts}"
echo "dataset-name: ${dataset_name}"

python3 -m sglang.benchmark.serving \
    --backend sglang \
    --model "${model}" \
    --dataset-name "${dataset_name}" \
    --host "${host}" \
    --port "${port}" \
    --num-prompts "${num_prompts}" \
    --random-input "${input_tokens}" \
    --random-output "${output_tokens}" \
    --random-range-ratio 1.0 \
    --warmup-requests "${warmup_requests}" \
    --max-concurrency "${max_concurrency}" \
    --profile \
    2>&1 | tee "${profile_log_file}"

if ! grep -Fxq 'Profiler started' "$profile_log_file" || \
   ! grep -Fxq 'Profiler stopped' "$profile_log_file"; then
  echo "Profiling failed: check /start_profile and /stop_profile in the server log and use the same admin key in server and client." >&2
  exit 1
fi
