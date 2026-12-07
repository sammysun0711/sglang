#!/usr/bin/env bash
set -euo pipefail

# Full GSM8K with the validated 8-shot chat format.
# Usage: case=glm5.3-flash ./run_gsm8k_acc.sh
WORK_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "${1:-${case:-glm5.3}}" in
  glm5.3) DEFAULT_MODEL=glm-5.3; DEFAULT_TOKENIZER=/models/GLM-5.3 ;;
  -h|--help) echo 'Usage: [case=glm5.3 LOG_DIR=... LIMIT=none] ./run_gsm8k_acc.sh [glm5.3]'; exit 0 ;;
  *) echo 'Model must be glm5.3' >&2; exit 2 ;;
esac

MODEL_NAME=${MODEL_NAME:-$DEFAULT_MODEL}
TOKENIZER=${TOKENIZER:-$DEFAULT_TOKENIZER}
MODEL_API=${MODEL_API:-local-chat-completions}
[[ "${RAW:-0}" == 1 ]] && MODEL_API=local-completions
CHAT_ARGS=(--apply_chat_template --fewshot_as_multiturn true)
API_ROUTE=chat/completions
MODEL_EXTRA=',tokenized_requests=False,eos_string=</s>'
if [[ "$MODEL_API" == local-completions ]]; then
  CHAT_ARGS=(); API_ROUTE=completions; MODEL_EXTRA=''
fi
PORT=${PORT:-30001}
URL=${URL:-http://127.0.0.1:$PORT}
BASE_URL=${BASE_URL:-${URL%/}/v1/$API_ROUTE}
TASKS=${TASKS:-gsm8k}
NUM_FEWSHOT=${NUM_FEWSHOT:-8}
LIMIT=${LIMIT:-none}
CONCURRENCY=${CONCURRENCY:-8}
MAX_GEN_TOKS=${MAX_GEN_TOKS:-4096}
MAX_LENGTH=${MAX_LENGTH:-32768}
MAX_RETRIES=${MAX_RETRIES:-3}
TIMEOUT=${TIMEOUT:-1800}
LOG_DIR=${LOG_DIR:-${OUT_DIR:-$WORK_DIR/logs}}
TS=$(date -u +%Y%m%d_%H%M%S)

LIMIT_ARGS=()
[[ "$LIMIT" != none && -n "$LIMIT" ]] && LIMIT_ARGS=(--limit "$LIMIT")
CMD=(lm_eval --model "$MODEL_API"
  --model_args "model=$MODEL_NAME,tokenizer=$TOKENIZER,base_url=$BASE_URL,num_concurrent=$CONCURRENCY,max_retries=$MAX_RETRIES,max_gen_toks=$MAX_GEN_TOKS,max_length=$MAX_LENGTH,timeout=$TIMEOUT,trust_remote_code=True${MODEL_ARGS_EXTRA-$MODEL_EXTRA}"
  --tasks "$TASKS" --num_fewshot "$NUM_FEWSHOT" --gen_kwargs "${GEN_KWARGS:-temperature=0}"
  --output_path "$LOG_DIR/lm_eval_$TS" --log_samples
  "${CHAT_ARGS[@]}" "${LIMIT_ARGS[@]}")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${CMD[@]}"; printf '\n'; exit 0
fi
mkdir -p "$LOG_DIR"
"${CMD[@]}" 2>&1 | tee "$LOG_DIR/acc_${TASKS##*/}_$TS.log"
