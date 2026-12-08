#!/usr/bin/env bash
# Direct TP8 launcher for the measured GLM-5.3 configuration.
set -euo pipefail

WORK_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Profiling requires a nonempty key at server startup; the clients read this file.
if [[ -z "${SGLANG_ADMIN_API_KEY:-}" ]]; then
  if [[ ! -s "$WORK_DIR/.sglang-admin-key" ]]; then
    (umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' > "$WORK_DIR/.sglang-admin-key")
    chmod 600 "$WORK_DIR/.sglang-admin-key"
  fi
  SGLANG_ADMIN_API_KEY=$(<"$WORK_DIR/.sglang-admin-key")
fi
export SGLANG_ADMIN_API_KEY

export SGLANG_DSA_GFX942_FLYDSL_MQA_LOGITS=1
mkdir -p "$WORK_DIR/logs"
echo "Launching on port 30001 with admin authentication enabled."

sglang serve \
  --model-path /models/GLM-5.3 \
  --tp 8 \
  --chunked-prefill-size 32768 \
  --mem-fraction-static "${MEM_FRACTION_STATIC:-0.85}" \
  --cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS_DECODE:-64}" \
  --max-running-requests 64 \
  --watchdog-timeout 1200 \
  --host 0.0.0.0 \
  --port 30001 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --attention-backend dsa --dsa-prefill-backend aiter --dsa-decode-backend aiter \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 7 --speculative-eagle-topk 1 --speculative-num-draft-tokens 8 \
  --speculative-accept-threshold-single 1 --speculative-accept-threshold-acc 1 \
  --speculative-use-rejection-sampling --speculative-adaptive \
  --speculative-adaptive-config "$WORK_DIR/adaptive_glm53.json" \
  --enable-fused-qk-norm-rope --enable-dp-lm-head --enable-aiter-allreduce-fusion --enable-cache-report \
  --kv-cache-dtype bf16 \
  2>&1 | tee "$WORK_DIR/logs/glm5.3-dsa-mtp-advaptive-bf16-kv.log"
