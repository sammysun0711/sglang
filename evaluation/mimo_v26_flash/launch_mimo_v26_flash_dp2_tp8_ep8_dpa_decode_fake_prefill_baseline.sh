#!/usr/bin/env bash
set -euo pipefail

# Eight GPUs: global TP8 / EP8, two attention TP4 groups, dense TP1, DFlash.
# Fake-prefill decode launcher for gfx942 with simulated acceptance mean 3.5.
# Throughput tests use fake expert routing, fake prefill, and simulated acceptance.
# EP8 defaults to MegaMoE with native MXFP4 experts (A8W4).
# Set MOE_A2A_BACKEND=mori for the MoRI baseline.
# Native EP A8W4 uses built-in kernel configs; AITER_CONFIG_FMOE is optional
# for AITER paths that consume an external MoE recipe.
# Local MoE shape: model_dim=4096, inter_dim=2048, expert=32, topk=8.
# The EP1/TP8 adaptive CSV has different shapes and must not be reused here.
# Set SGLANG_MXFP4_TO_FP8_128BLOCK=1 for static FP8 blockscale conversion.
# Fast DFlash CPU staging and fused QKV quant / FP8 all-gather default to on.
# Set their SGLANG_* switches to 0 to disable them individually.
# MORI normal + SDMA=0 defaults to tuned FP8 dispatch / BF16 combine in one JSON.
# MORI_EP_LAUNCH_CONFIG_MODE=MANUAL disables communication tuning.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EVALUATION_DIR="$(dirname -- "${SCRIPT_DIR}")"
SGLANG_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# Accept the older decode-launcher names while preferring baseline names.
if [[ -z "${MODEL_PATH:-}" && -n "${MODEL:-}" ]]; then
  export MODEL_PATH="${MODEL}"
fi
if [[ -z "${SERVER_HOST:-}" && -n "${HOST:-}" ]]; then
  export SERVER_HOST="${HOST}"
fi
if [[ -z "${SERVER_PORT:-}" && -n "${PORT:-}" ]]; then
  export SERVER_PORT="${PORT}"
fi
if [[ -z "${SPECULATIVE_DRAFT_MODEL_PATH:-}" && -n "${SPECULATIVE_DRAFT_MODEL:-}" ]]; then
  export SPECULATIVE_DRAFT_MODEL_PATH="${SPECULATIVE_DRAFT_MODEL}"
fi

MODEL_PATH="${MODEL_PATH:-/models/MiMo-V2.6-Flash-MOPD/}"
export SPECULATIVE_DRAFT_MODEL_PATH="${SPECULATIVE_DRAFT_MODEL_PATH:-${MODEL_PATH%/}/dflash}"
export DFLASH_BLOCK_SIZE="${DFLASH_BLOCK_SIZE:-8}"
SERVER_HOST="${SERVER_HOST:-127.0.0.1}"
SERVER_PORT="${SERVER_PORT:-30001}"
export AITER_ROOT="${AITER_ROOT:-/sgl-workspace/aiter}"
export PYTHONPATH="${SGLANG_ROOT}/python:${AITER_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

export SGLANG_MXFP4_TO_FP8_128BLOCK="${SGLANG_MXFP4_TO_FP8_128BLOCK:-0}"
export SGLANG_INT4_WEIGHT=0
case "${SGLANG_MXFP4_TO_FP8_128BLOCK}" in
  1)
    moe_weight_description="static FP8 blockscale MoE weights converted from MXFP4 at load time"
    ;;
  0)
    moe_weight_description="native MXFP4 MoE weights with gfx942 EP A8W4 kernels"
    ;;
  *)
    echo "SGLANG_MXFP4_TO_FP8_128BLOCK must be 0 or 1" >&2
    exit 2
    ;;
esac
if [[ -n "${AITER_CONFIG_FMOE:-}" ]]; then
  export AITER_CONFIG_FMOE
  if [[ "${DRY_RUN:-0}" != "1" && ! -r "${AITER_CONFIG_FMOE}" ]]; then
    echo "AITER_CONFIG_FMOE is not readable: ${AITER_CONFIG_FMOE}" >&2
    exit 2
  fi
else
  unset AITER_CONFIG_FMOE
fi
# MiMo's encoder otherwise defaults to a CUDA-only attention implementation.
export MM_ATTENTION_BACKEND=aiter_attn
# gfx942 CK LINEAR prefill has no single-token generation-health kernel.
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
export SGLANG_ENABLE_ASYNC_ASSERT=1
export SGLANG_FUSED_ASYNC_OOB_CHECKS="${SGLANG_FUSED_ASYNC_OOB_CHECKS:-1}"

export SGLANG_USE_AITER=1
export SGLANG_MOE_PADDING=1
export SGLANG_SET_CPU_AFFINITY=1
export HSA_NO_SCRATCH_RECLAIM=1
export MC_GID_INDEX=3
export MC_TE_METRIC=1
export NCCL_MIN_NCHANNELS="${NCCL_MIN_NCHANNELS:-112}"
export SGLANG_SPEC_NAN_DETECTION=1
export SGLANG_SPEC_OOB_DETECTION=1
export SGLANG_MIMO_EAGLE_HIP_NONGREEDY_VERIFY="${SGLANG_MIMO_EAGLE_HIP_NONGREEDY_VERIFY:-1}"
export SGLANG_USE_AITER_CK_BLOCKSCALE_BPRESHUFFLE=1

# Match the Flash accuracy baseline's communication and attention settings.
unset ROCM_QUICK_REDUCE_QUANTIZATION
export SGLANG_MIMO_MIXED_ROUTER=0
export SGLANG_FLYPA_MIMO_PREFILL="${SGLANG_FLYPA_MIMO_PREFILL:-1}"
export SGLANG_FLYDSL_MIMO_PREFILL=0
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
export SGLANG_AITER_KV_CACHE_LAYOUT=vectorized_5d
export SGLANG_AITER_UNIFIED_VERIFY=1
# Each attention TP4 group has two local draft KV heads. FlyDSL uses BF16 SHUFFLE-5D;
# setting SGLANG_AITER_PA_DECODE_IMPL=gluon restores the NHD draft fallback.
export SGLANG_USE_AITER_UNIFIED_ATTN=1
export SGLANG_DFLASH_FUSED_COMPACT_KV="${SGLANG_DFLASH_FUSED_COMPACT_KV:-1}"
export SGLANG_DFLASH_FAST_CPU_STAGING="${SGLANG_DFLASH_FAST_CPU_STAGING:-1}"
# Size the windowed draft's host buffers from a length bound instead of copying the
# exact compact lengths back from the device every step, which waits for the previous
# verify. Only valid with the fused compact draft table, so it follows that switch.
export SGLANG_ENABLE_DFLASH_DRAFT_LEN_BOUND="${SGLANG_ENABLE_DFLASH_DRAFT_LEN_BOUND:-${SGLANG_DFLASH_FUSED_COMPACT_KV}}"
# Keep draft mask rows in the graph input buffer; update only verified tokens.
export SGLANG_ENABLE_DFLASH_CACHE_MASK_EMBEDDING="${SGLANG_ENABLE_DFLASH_CACHE_MASK_EMBEDDING:-1}"
# Draft LM-head rows per GEMM. 4096 covers the whole candidate batch (7 rows per
# request) of up to 585 requests per DP replica, so each TP rank runs one GEMM.
export SGLANG_DFLASH_GREEDY_CHUNK_SIZE="${SGLANG_DFLASH_GREEDY_CHUNK_SIZE:-4096}"
# Target verification: each attention-TP rank collects full-vocabulary logits only for
# the requests it owns, and the ranks exchange compact token/acceptance results.
export SGLANG_DFLASH_REQUEST_OWNER_VERIFY="${SGLANG_DFLASH_REQUEST_OWNER_VERIFY:-1}"
export SGLANG_AITER_PA_DECODE_IMPL="${SGLANG_AITER_PA_DECODE_IMPL:-flydsl}"
export SGLANG_AITER_TARGET_VERIFY_SWA_IMPL="${SGLANG_AITER_TARGET_VERIFY_SWA_IMPL:-${SGLANG_AITER_PA_DECODE_IMPL}}"
export SGLANG_AITER_DFLASH_SWA_IMPL="${SGLANG_AITER_DFLASH_SWA_IMPL:-${SGLANG_AITER_PA_DECODE_IMPL}}"
# FlyDSL handles Qlen8 directly; retain qlen-1 expansion for the Gluon fallback.
export SGLANG_AITER_VEC5D_TARGET_VERIFY_QLEN1=1
# Target-verify SWA layers share one FlyDSL work plan per forward.
export SGLANG_MIMO_GROUPED_PA_SWA="${SGLANG_MIMO_GROUPED_PA_SWA:-1}"
# Queue the next step's preparation on a separate stream instead of blocking the
# host until target verification completes; set 0 to restore the blocking wait.
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM="${SGLANG_ENABLE_OVERLAP_PLAN_STREAM:-1}"
# Zero lets AITER select cached/calibrated PA partitions and query splits before
# graph capture. Explicit SGLANG_FLYDSL_PA_* overrides remain available.
export SGLANG_FLYDSL_PA_NUM_PARTITIONS="${SGLANG_FLYDSL_PA_NUM_PARTITIONS:-0}"
export CUDA_GRAPH_BACKEND_DECODE="${CUDA_GRAPH_BACKEND_DECODE:-full}"
export CUDA_GRAPH_BS_DECODE="${CUDA_GRAPH_BS_DECODE:-}"
export REASONING_PARSER="${REASONING_PARSER:-mimo}"
# DPA divides both limits by DP2
# Leave one extra request slot per DP for the benchmark batch.
export MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-514}"
export TOKENIZER_WORKER_NUM="${TOKENIZER_WORKER_NUM:-1}"
export SERVER_RANDOM_SEED="${SERVER_RANDOM_SEED:-12345}"
# Unified decode matrix budget; AITER applies 0.85 at this context length,
# so the default effective memory fraction is 1.07 * 0.85 = 0.9095.
export MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-1.07}"
export SWA_FULL_TOKENS_RATIO="${SWA_FULL_TOKENS_RATIO:-0.015}"
export CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-32768}"
export KV_CACHE_DTYPE=bf16
export DISABLE_RADIX_CACHE="${DISABLE_RADIX_CACHE:-1}"
export ENABLE_TWO_BATCH_OVERLAP="${ENABLE_TWO_BATCH_OVERLAP:-0}"
if [[ "${ENABLE_TWO_BATCH_OVERLAP}" != "0" ]]; then
  echo "Two-batch overlap is not supported by this MiMo DP-attention baseline" >&2
  exit 2
fi

# Pre-MoE RMS/quant fusion is EP1-only.
export SGLANG_MIMO_FUSED_RMS_MOE_QUANT=0
# Fuse QKV RMSNorm/quant and use packed FP8 all-gather by default.
export SGLANG_MIMO_FUSED_RMS_QKV_QUANT="${SGLANG_MIMO_FUSED_RMS_QKV_QUANT:-1}"
# One kernel per MoE layer for the stable router weights and the HIP padding fills
# (expert id 0 and zero weight for padded rows) instead of thirteen small ones.
export SGLANG_MIMO_FUSED_STABLE_ROUTER_WEIGHTS="${SGLANG_MIMO_FUSED_STABLE_ROUTER_WEIGHTS:-1}"
export SGLANG_AITER_MIMO_FRESH_BF16_ASM=0
export SGLANG_AITER_MIMO_FRESH_BF16_ASM_VARLEN=0
export SGLANG_AITER_MIMO_FRESH_BF16_SWA_VARLEN=0
# Throughput-only simulation: sample bonus-inclusive lengths 3/4 equally.
# 3.5 is the expected mean; a finite run need not average exactly 3.5.
export SGLANG_SIMULATE_ACC_LEN=3.5
export SGLANG_SIMULATE_ACC_METHOD=match-expected

MOE_A2A_BACKEND="${MOE_A2A_BACKEND:-megamoe}"
a2a_args=(--moe-a2a-backend "${MOE_A2A_BACKEND}")
if [[ "${MOE_A2A_BACKEND}" == "megamoe" ]]; then
  export MORI_SHMEM_HEAP_SIZE="${MORI_SHMEM_HEAP_SIZE:-8G}"
  # At the default request limit TP4 scatters 257 DFlash8 requests per DP.
  export SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR="${SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR:-1024}"
  export SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR="${SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR:-1024}"
elif [[ "${MOE_A2A_BACKEND}" == "mori" ]]; then
  export MORI_MODE="${MORI_MODE:-normal}"
  export MORI_SHMEM_MODE="${MORI_SHMEM_MODE:-ISOLATION}"
  export MORI_ENABLE_SDMA="${MORI_ENABLE_SDMA:-0}"
  export SGLANG_MORI_DISPATCH_DTYPE="${SGLANG_MORI_DISPATCH_DTYPE:-fp8}"
  export SGLANG_MORI_COMBINE_DTYPE="${SGLANG_MORI_COMBINE_DTYPE:-bf16}"
  # Official MORI full sweeps: H4096/topk8, FP8 dispatch and BF16 combine.
  # Single-DP BS: 12,24,40,96,152,208,240,256,260,272,288,300 (tokens/rank=2*BS).
  # Other kernels/dtypes retain MANUAL; the bundled JSON covers normal + SDMA=0.
  mori_launch_config_default=MANUAL
  if [[ "${MORI_MODE}" == "normal" && "${MORI_ENABLE_SDMA}" == "0" &&
        "${SGLANG_MORI_DISPATCH_DTYPE}" == "fp8" && "${SGLANG_MORI_COMBINE_DTYPE}" == "bf16" ]]; then
    mori_launch_config_default=AUTO
  fi
  export MORI_EP_LAUNCH_CONFIG_MODE="${MORI_EP_LAUNCH_CONFIG_MODE:-${mori_launch_config_default}}"
  export MORI_EP_TUNING_CONFIG="${MORI_EP_TUNING_CONFIG:-${SCRIPT_DIR}/gfx942_mimo_v26_flash_ep8_mori_a2a_decode.json}"
  unset MORI_DISABLE_P2P
  case "${MORI_MODE}" in
    normal|low_latency|auto) ;;
    *) echo "MORI_MODE must be normal, low_latency, or auto" >&2; exit 2 ;;
  esac
  case "${MORI_EP_LAUNCH_CONFIG_MODE}" in
    MANUAL) ;;
    AUTO)
      if [[ "${mori_launch_config_default}" != "AUTO" ]]; then
        echo "Bundled MORI AUTO config requires normal, SDMA=0, FP8 dispatch and BF16 combine; use MANUAL for other configurations" >&2
        exit 2
      fi
      if [[ ! -r "${MORI_EP_TUNING_CONFIG}" ]]; then
        echo "MORI tuning config is not readable: ${MORI_EP_TUNING_CONFIG}" >&2
        exit 2
      fi
      ;;
    *) echo "MORI_EP_LAUNCH_CONFIG_MODE must be MANUAL or AUTO" >&2; exit 2 ;;
  esac
  if [[ "${MORI_ENABLE_SDMA}" != "0" && "${MORI_ENABLE_SDMA}" != "1" ]]; then
    echo "MORI_ENABLE_SDMA must be 0 or 1" >&2
    exit 2
  fi
  a2a_args+=(--deepep-mode "${MORI_MODE}")
else
  echo "MOE_A2A_BACKEND must be mori or megamoe" >&2
  exit 2
fi

export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT="${SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT:-5000}"
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT="${SGLANG_DISAGGREGATION_WAITING_TIMEOUT:-5000}"
DECODE_LOG_INTERVAL="${DECODE_LOG_INTERVAL:-1}"
WATCHDOG_TIMEOUT="${WATCHDOG_TIMEOUT:-1200}"

for name in MAX_RUNNING_REQUESTS TOKENIZER_WORKER_NUM DFLASH_BLOCK_SIZE \
  CHUNKED_PREFILL_SIZE DECODE_LOG_INTERVAL WATCHDOG_TIMEOUT; do
  if ! [[ "${!name}" =~ ^[1-9][0-9]*$ ]]; then
    echo "${name} must be a positive integer, observed '${!name}'" >&2
    exit 2
  fi
done
if (( MAX_RUNNING_REQUESTS < 2 || CHUNKED_PREFILL_SIZE < 2 )); then
  echo "MAX_RUNNING_REQUESTS and CHUNKED_PREFILL_SIZE must be at least 2 for DP2" >&2
  exit 2
fi
if (( DFLASH_BLOCK_SIZE < 4 )); then
  echo "DFLASH_BLOCK_SIZE must be at least 4 for simulated acceptance length 3.5" >&2
  exit 2
fi
# Request and graph batch sizes are per DP worker after the DP2 split.
max_running_per_dp=$((MAX_RUNNING_REQUESTS / 2))
export CUDA_GRAPH_MAX_BS_DECODE="${CUDA_GRAPH_MAX_BS_DECODE:-${max_running_per_dp}}"
if ! [[ "${CUDA_GRAPH_MAX_BS_DECODE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "CUDA_GRAPH_MAX_BS_DECODE must be a positive integer" >&2
  exit 2
fi
if [[ -n "${CUDA_GRAPH_BS_DECODE}" ]]; then
  read -r -a graph_sizes <<< "${CUDA_GRAPH_BS_DECODE}"
  for graph_bs in "${graph_sizes[@]}"; do
    if ! [[ "${graph_bs}" =~ ^[1-9][0-9]*$ ]]; then
      echo "CUDA_GRAPH_BS_DECODE must contain positive integers" >&2
      exit 2
    fi
  done
fi
# Target verify has DFLASH_BLOCK_SIZE tokens/request, then TP4 scatters tokens
# before MORI. The graph runner clamps buckets to the per-DP request pool,
# rounded up to TP4. Bound that padding too: default ceil(257/4)*8 = 520 rows/rank.
# Pure PD decode skips prefill, so chunk size is not a dispatch-capacity floor.
if [[ "${MOE_A2A_BACKEND}" == "mori" ]]; then
  mori_dispatch_required=$(( ((max_running_per_dp + 3) / 4) * DFLASH_BLOCK_SIZE ))
  export SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK="${SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-${mori_dispatch_required}}"
  if ! [[ "${SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK}" =~ ^[1-9][0-9]*$ ]] ||
     (( SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK < mori_dispatch_required )); then
    echo "MORI dispatch capacity must be at least ${mori_dispatch_required} for DP2/TP4 padded DFlash verify" >&2
    exit 2
  fi
fi
# This env is per worker and is not divided by DP2 in the allocator.
export SGLANG_DISAGGREGATION_NUM_PRE_ALLOCATE_REQS="${SGLANG_DISAGGREGATION_NUM_PRE_ALLOCATE_REQS:-$((MAX_RUNNING_REQUESTS / 2))}"
if ! [[ "${SGLANG_DISAGGREGATION_NUM_PRE_ALLOCATE_REQS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "SGLANG_DISAGGREGATION_NUM_PRE_ALLOCATE_REQS must be a positive integer" >&2
  exit 2
fi
if [[ -n "${MAX_TOTAL_TOKENS:-}" ]] && ! [[ "${MAX_TOTAL_TOKENS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "MAX_TOTAL_TOKENS must be a positive integer when set" >&2
  exit 2
fi
if [[ -n "${SERVER_RANDOM_SEED}" ]] && ! [[ "${SERVER_RANDOM_SEED}" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "SERVER_RANDOM_SEED must be a non-negative integer or unset" >&2
  exit 2
fi

export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
export LOG_DIR="${LOG_DIR:-${EVALUATION_DIR}/logs/mimo_v26_flash_dp2_tp8_ep8_decode_fake_prefill_${RUN_ID}}"
export LOG_FILE="${LOG_FILE:-${SERVER_LOG_FILE:-server_dp2_tp8_ep8_dpa_dflash_decode_fake_prefill.log}}"
if [[ "${LOG_FILE}" = /* ]]; then
  LOG_DIR="$(dirname -- "${LOG_FILE}")"
  LOG_FILE="$(basename -- "${LOG_FILE}")"
fi

seed_args=()
if [[ -n "${SERVER_RANDOM_SEED}" ]]; then
  seed_args+=(--random-seed "${SERVER_RANDOM_SEED}")
fi

cuda_graph_args=(
  --cuda-graph-backend-decode "${CUDA_GRAPH_BACKEND_DECODE}"
  --cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS_DECODE}"
)
if [[ -n "${CUDA_GRAPH_BS_DECODE}" ]]; then
  read -r -a cuda_graph_bs <<< "${CUDA_GRAPH_BS_DECODE}"
  cuda_graph_args+=(--cuda-graph-bs-decode "${cuda_graph_bs[@]}")
fi

custom_all_reduce_args=()
custom_all_reduce_status=enabled
if [[ "${DISABLE_CUSTOM_ALL_REDUCE:-0}" == "1" ]]; then
  custom_all_reduce_args+=(--disable-custom-all-reduce)
  custom_all_reduce_status=disabled
fi

radix_cache_args=()
radix_cache_status=enabled
if [[ "${DISABLE_RADIX_CACHE}" == "1" ]]; then
  radix_cache_args+=(--disable-radix-cache)
  radix_cache_status=disabled
fi

decode_args=(
  --disaggregation-mode decode
  --disaggregation-transfer-backend fake
  --decode-log-interval "${DECODE_LOG_INTERVAL}"
  --watchdog-timeout "${WATCHDOG_TIMEOUT}"
)
if [[ -n "${MAX_TOTAL_TOKENS:-}" ]]; then
  decode_args+=(--max-total-tokens "${MAX_TOTAL_TOKENS}")
fi

echo "MiMo-V2.6-Flash: ${moe_weight_description}"
echo "MoE recipe file: ${AITER_CONFIG_FMOE:-default lookup (native EP A8W4 uses built-in configs)}"
echo "Configuration: model=${MODEL_PATH}, global-tp=8, attention-dp=2 x tp=4, ep=8, moe-tp=1, dense-tp=1, dp-attention=enabled, dp-lm-head=enabled, max-running=${MAX_RUNNING_REQUESTS}, page=64, chunked-prefill=${CHUNKED_PREFILL_SIZE}, mem=${MEM_FRACTION_STATIC}, swa=${SWA_FULL_TOKENS_RATIO}, kv-cache-dtype=${KV_CACHE_DTYPE}"
echo "Per-DP limits: requests=$((MAX_RUNNING_REQUESTS / 2)), chunked-prefill=$((CHUNKED_PREFILL_SIZE / 2))"
echo "Attention: target-verify=${SGLANG_AITER_PA_DECODE_IMPL}, target-swa=${SGLANG_AITER_TARGET_VERIFY_SWA_IMPL}, draft-swa=${SGLANG_AITER_DFLASH_SWA_IMPL}, qlen1=${SGLANG_AITER_VEC5D_TARGET_VERIFY_QLEN1}, pa-partitions=${SGLANG_FLYDSL_PA_NUM_PARTITIONS} (0=auto), grouped-swa=${SGLANG_MIMO_GROUPED_PA_SWA}, plan-stream=${SGLANG_ENABLE_OVERLAP_PLAN_STREAM}, decode-graph=${CUDA_GRAPH_BACKEND_DECODE}, decode-graph-max-bs=${CUDA_GRAPH_MAX_BS_DECODE}, decode-graph-bs=${CUDA_GRAPH_BS_DECODE:-default}"
echo "Speculation: DFLASH, block=${DFLASH_BLOCK_SIZE}, draft=${SPECULATIVE_DRAFT_MODEL_PATH}, draft-attention=aiter/${SGLANG_AITER_DFLASH_SWA_IMPL}, draft-kv=bf16, draft-window=1024, acceptance=simulated"
echo "DFlash logits: draft-greedy-chunk=${SGLANG_DFLASH_GREEDY_CHUNK_SIZE} rows per GEMM (TP exchanges maxima and token IDs); request-owner-verify=${SGLANG_DFLASH_REQUEST_OWNER_VERIFY}"
echo "DFlash embedding: mask-cache=${SGLANG_ENABLE_DFLASH_CACHE_MASK_EMBEDDING} (graph verified rows updated in place)"
echo "Optimizations: FlyPA prefill=${SGLANG_FLYPA_MIMO_PREFILL}; compact draft table=${SGLANG_DFLASH_FUSED_COMPACT_KV}; draft-len-bound=${SGLANG_ENABLE_DFLASH_DRAFT_LEN_BOUND}; cpu-staging=${SGLANG_DFLASH_FAST_CPU_STAGING}; fused bounds checks=${SGLANG_FUSED_ASYNC_OOB_CHECKS}; fused-rms-moe=${SGLANG_MIMO_FUSED_RMS_MOE_QUANT}; fused-rms-qkv=${SGLANG_MIMO_FUSED_RMS_QKV_QUANT}; fused-router=${SGLANG_MIMO_FUSED_STABLE_ROUTER_WEIGHTS}"
echo "Simulated acceptance: expected bonus-inclusive length=${SGLANG_SIMULATE_ACC_LEN}, method=${SGLANG_SIMULATE_ACC_METHOD} (throughput only)"
echo "Fake prefill: disaggregation-mode=decode, transfer-backend=fake"
if [[ "${MOE_A2A_BACKEND}" == "megamoe" ]]; then
  echo "MegaMoE: large_M=${SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR}, small_M=${SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR}"
else
  echo "MORI: mode=${MORI_MODE}, sdma=${MORI_ENABLE_SDMA}, launch-config=${MORI_EP_LAUNCH_CONFIG_MODE}, tuning-config=${MORI_EP_TUNING_CONFIG:-unset} (AUTO only), dispatch=${SGLANG_MORI_DISPATCH_DTYPE}, combine=${SGLANG_MORI_COMBINE_DTYPE}, capacity/rank=${SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK}"
fi
echo "Expert routing: fake (throughput only)"
echo "Decode: preallocate-reqs=${SGLANG_DISAGGREGATION_NUM_PRE_ALLOCATE_REQS}, log-interval=${DECODE_LOG_INTERVAL}, watchdog=${WATCHDOG_TIMEOUT}, max-total-tokens=${MAX_TOTAL_TOKENS:-auto}"
echo "Quick Reduce: disabled; mixed-router=${SGLANG_MIMO_MIXED_ROUTER}; custom all-reduce=${custom_all_reduce_status}; radix cache=${radix_cache_status}; tbo=${ENABLE_TWO_BATCH_OVERLAP}"
echo "Tokenizer workers: ${TOKENIZER_WORKER_NUM}; server seed: ${SERVER_RANDOM_SEED:-auto}"
echo "Server log: ${LOG_DIR}/${LOG_FILE}"

server_cmd=("${PYTHON_BIN}" -u -m sglang.launch_server \
  --mm-attention-backend "${MM_ATTENTION_BACKEND}" \
  --model-path "${MODEL_PATH}" \
  --skip-server-warmup \
  --tp-size 8 \
  --dp-size 2 \
  --ep-size 8 \
  --enable-dp-attention \
  --enable-dp-lm-head \
  "${a2a_args[@]}" \
  --ep-dispatch-algorithm fake \
  --moe-dense-tp-size 1 \
  --moe-runner-backend aiter \
  --speculative-moe-a2a-backend none \
  --speculative-moe-runner-backend aiter \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "${SPECULATIVE_DRAFT_MODEL_PATH}" \
  --speculative-dflash-block-size "${DFLASH_BLOCK_SIZE}" \
  --speculative-draft-attention-backend aiter \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-draft-window-size 1024 \
  --tokenizer-worker-num "${TOKENIZER_WORKER_NUM}" \
  "${seed_args[@]}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS}" \
  --host "${SERVER_HOST}" \
  --port "${SERVER_PORT}" \
  --trust-remote-code \
  --reasoning-parser "${REASONING_PARSER}" \
  --tool-call-parser mimo \
  --mem-fraction-static "${MEM_FRACTION_STATIC}" \
  --swa-full-tokens-ratio "${SWA_FULL_TOKENS_RATIO}" \
  --context-length 1048576 \
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}" \
  --max-prefill-tokens 1048576 \
  --attention-backend aiter \
  --kv-cache-dtype "${KV_CACHE_DTYPE}" \
  --page-size 64 \
  "${radix_cache_args[@]}" \
  "${cuda_graph_args[@]}" \
  "${custom_all_reduce_args[@]}" \
  "${decode_args[@]}" \
  "$@" \
)

printf 'Command:'
printf ' %q' "${server_cmd[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

mkdir -p -- "${LOG_DIR}"
"${server_cmd[@]}" 2>&1 | tee "${LOG_DIR}/${LOG_FILE}"
