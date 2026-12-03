// Qwen4-35B-A3B MI355X BF16 TP1 + EAGLE 3/1/4 — measured on
// perf/qwen4-35b-a3b-sglang @ d2b1f34b3b (baseline 8cc91759f3).
// Speed: random ISL 8192 / OSL 1024, --random-range-ratio 1, 10×concurrency
// prompts, 2 warmups, seed 1. tokens_per_sec_per_gpu is total (in+out) tok/s
// on the single chip (= output_tok/s × (8192+1024)/1024).
// Accuracy: sgl-eval 0.1.3, full GSM8K (1319) and GPQA Diamond (198).

export const benchmarks = [
  {
    match: { hw: "mi355x", variant: "default", quant: "bf16", strategy: "balanced", nodes: "single" },
    sglang_version: "perf/qwen4-35b-a3b-sglang @ d2b1f34b3b",
    accuracy: { gsm8k_pct: 96.84, gpqa_pct: 82.32 },
    speed: [
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 1 },
        ttft_ms: 148, tpot_ms: 2.161, tokens_per_sec_per_gpu: 3902 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 2 },
        ttft_ms: 161, tpot_ms: 2.410, tokens_per_sec_per_gpu: 6777 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 4 },
        ttft_ms: 158, tpot_ms: 3.023, tokens_per_sec_per_gpu: 9418 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 8 },
        ttft_ms: 159, tpot_ms: 4.032, tokens_per_sec_per_gpu: 16404 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 16 },
        ttft_ms: 165, tpot_ms: 5.959, tokens_per_sec_per_gpu: 22551 },
      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 32 },
        ttft_ms: 227, tpot_ms: 9.400, tokens_per_sec_per_gpu: 28578 },
    ],
  },
];
