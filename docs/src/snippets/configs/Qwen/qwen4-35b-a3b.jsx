// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port`
// literals — the engine injects them.
//
// Qwen4-35B-A3B: 35B-total / 3B-active hybrid GDN + QSA MoE (Qwen4-Exp family), day-0
// BF16 checkpoint. One verified AMD recipe: MI355X TP1 with aiter attention, EAGLE
// 3/1/4, and the SGLang-only gfx950 opts on perf/qwen4-35b-a3b-sglang @ d2b1f34b3b
// (QSA split-K, HC combine+norm + BLAS prefill mix, fused 1-D M-RoPE, packed GDN
// in_proj + tuned row-major small-M GEMMs). An 8-GPU host runs eight independent
// TP1 servers (CUDA_VISIBLE_DEVICES=0..7), not TP8.

export const config = {
  modelName: "Qwen4-35B-A3B",

  supportedHardware: ["mi355x"],

  variants: [
    { id: "default", label: "Default" },
  ],
  quantizations: [
    { id: "bf16", label: "BF16" },
  ],
  // One measured operating point — EAGLE 3/1/4 on a single MI355X — parks under
  // balanced (union of chips; unused tiers grey out).
  strategies: [
    { id: "balanced", label: "Balanced" },
  ],
  nodesOptions: [
    { id: "single", label: "Single Node" },
  ],

  modelNames: {
    "default|bf16": "Qwen/Qwen4-35B-A3B",
  },

  placeholders: {
    HOST_IP:   { target: "command", label: "Bind host",         default: "0.0.0.0"         },
    PORT:      { target: "command", label: "Bind port",         default: "30000"           },
    NODE0_IP:  { target: "command", label: "Head node IP",      default: "<node0-ip>"      },
    NODE_RANK: { target: "command", label: "This node rank",    default: "<node-rank>"     },
    HF_TOKEN:  { target: "command", label: "HF token (Docker)", default: "<your-hf-token>" },
    CURL_HOST: { target: "curl",    label: "Server host",       default: "localhost"       },
    CURL_PORT: { target: "curl",    label: "Server port",       default: "30000"           },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{ "model": "{{MODEL_NAME}}", "messages": [{"role":"user","content":"Hello"}] }'`,

  benchmarkCommands: {
    speed:
`python3 -m sglang.benchmark.serving \\
  --backend sglang \\
  --host {{CURL_HOST}} --port {{CURL_PORT}} \\
  --tokenizer {{MODEL_NAME}} \\
  --dataset-name random \\
  --random-input-len {{ISL}} --random-output-len {{OSL}} --random-range-ratio 1 \\
  --num-prompts {{NUM_PROMPTS}} --max-concurrency {{MAX_CONCURRENCY}} \\
  --warmup-requests 2 --seed 1`,
    accuracy: {
      gsm8k_pct:
`# To install sgl-eval: pip install sgl-eval==0.1.3
sgl-eval run gsm8k \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1 \\
  --num-examples 1319 --temperature 0 --max-tokens 8192 \\
  --num-threads 64`,
      gpqa_pct:
`# To install sgl-eval: pip install sgl-eval==0.1.3
sgl-eval run gpqa_diamond \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1 \\
  --num-examples 198 --temperature 0 --max-tokens 65536 \\
  --num-threads 64`,
    },
    // Matches bench_qwen4_35b_a3b.sh: 10 x concurrency prompts.
    numPromptsByConc: { 1: 10, 2: 20, 4: 40, 8: 80, 16: 160, 32: 320 },
  },

  defaultAccuracy: {
    default: { gsm8k_pct: 96.84, gpqa_pct: 82.32 },
  },

  accuracyLabels: [
    ["gsm8k_pct", "GSM8K", "%"],
    ["gpqa_pct",  "GPQA Diamond", "%"],
  ],

  // Local image built from rocm/sgl-dev:v0.5.23-rocm10-mi35x-20261122 with the
  // editable checkout at perf/qwen4-35b-a3b-sglang @ d2b1f34b3b. Not on a public
  // registry — build from the day-0 Dockerfile, or check that branch out into
  // the base image's /sgl-workspace/sglang.
  dockerImages: {
    mi355x: "qwen4-35b-a3b-sglang:v0.5.23-rocm10-mi35x-d2b1f34b3b",
  },

  github: {
    cookbookModel: "Qwen/Qwen4-35B-A3B",
  },

  playgroundFeatures: {
    attention: {
      knobs: [
        { id: "tp", label: "TP", values: [null, 1, 2, 4, 8] },
      ],
    },

    moe: {
      ep: { label: "EP", values: [null, 1, 2, 4, 8] },
    },

    parsers: {
      items: [
        { id: "reasoning", label: "Reasoning Parser", flag: "--reasoning-parser qwen3" },
        { id: "toolCall",  label: "Tool Call Parser", flag: "--tool-call-parser qwen3_coder" },
      ],
    },

    speculative: {
      options: [
        { id: "current", label: "Inherited from base" },
        { id: "off",     label: "Off (greedy)" },
        { id: "mtp",     label: "EAGLE / MTP",
          flags: ["--speculative-algorithm EAGLE", "--speculative-num-steps 3",
                  "--speculative-eagle-topk 1", "--speculative-num-draft-tokens 4"] },
      ],
    },
  },

  cells: [
    // ==== AMD MI355X BF16 TP1 + EAGLE 3/1/4 ====
    // Measured on d2b1f34b3b (baseline 8cc91759f3). ISL 8192 / OSL 1024, c=1..32.
    // CUDA_VISIBLE_DEVICES selects the GPU on ROCm (not HIP_VISIBLE_DEVICES).
    // AITER_CONFIG_FMOE / FLYDSL_RUNTIME_CACHE_DIR point at the tuned tables the
    // local image ships under /sgl-workspace/qwen4; omit them to fall back to
    // AITER's online defaults (slightly different MoE GEMM picks).
    {
      match: { hw: "mi355x", variant: "default", quant: "bf16", strategy: "balanced", nodes: "single" },
      verified: true,
      env: [
        "CUDA_VISIBLE_DEVICES=0",
        "SGLANG_USE_AITER=1",
        "SGLANG_USE_AITER_UNIFIED_ATTN=1",
        "AITER_FLYDSL_FORCE=1",
        "AITER_ONLINE_TUNE=0",
        "SGLANG_MAMBA_SSM_DTYPE=bfloat16",
        "AITER_CONFIG_FMOE=/sgl-workspace/qwen4/tuned_fmoe_merged.csv",
        "FLYDSL_RUNTIME_CACHE_DIR=/sgl-workspace/qwen4/flydsl_cache",
        "HSA_COREDUMP_PATTERN=/dev/null",
      ],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--trust-remote-code",
        "--tp-size 1",
        "--attention-backend aiter",
        "--linear-attn-verify-backend aiter",
        "--speculative-algorithm EAGLE",
        "--speculative-num-steps 3",
        "--speculative-eagle-topk 1",
        "--speculative-num-draft-tokens 4",
        "--max-running-requests 32",
        "--cuda-graph-config '{\"decode\":{\"backend\":\"full\",\"max_bs\":32}}'",
        "--disable-radix-cache",
        "--context-length 262144",
        "--model-loader-extra-config '{\"enable_multithread_load\": true}'",
        "--reasoning-parser qwen3",
        "--watchdog-timeout 1200",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
