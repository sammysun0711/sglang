# GLM-5.3 FP8 blockscale performance evaluation on MI325X

## Test conditions

- Hardware: 8 × AMD Instinct MI325X, gfx942, 304 CUs and 256 GiB per GPU.
- Target Model: `zai-org/GLM-5.3`, `GlmMoeDsaForCausalLM`, FP8 E4M3 weights with 128 × 128 block scales.
- Base docker image: `rocm/sgl-dev:v1.0.0-rocm10-mi30x-20261206`
- Source: SGLang `842ccefd8fa3ebaaa364fc7deb6a1f3a3bd68490` and AITER `a750f2424ee52c8c038686649bc14ca1cb1970cf`.
- Runtime: PyTorch `2.11.0+rocm10.0.0`, Triton `3.8.0+git669b31ac.rocm10.0.0`, FlyDSL `0.5.5`, SGLang kernel `0.4.12`, and EvalScope `1.15.1`.

## Accuracy verification

Full **GSM8K completed on all 1319 test questions** via lm-eval: 8-shot chat, 17 messages per question, greedy decoding, concurrency 8, generation cap 4096 tokens, configured maximum length 32768.

| Filter           | Correct / Total |      Exact match | Stderr (percentage points) |
| ---------------- | --------------: | ---------------: | -------------------------: |
| Flexible-extract |     1284 / 1319 | **97.35%** |                       0.44 |
| Strict-match     |     1285 / 1319 | **97.42%** |                       0.44 |

## Performance Benchmark on MI325X

- Serving: TP8, BF16 KV cache, page size **64**, DSA attention with AITER prefill/decode backends, FlyDSL MQA logits (`SGLANG_DSA_GFX942_FLYDSL_MQA_LOGITS=1`), chunked prefill **32768**, fused QK norm/RoPE, and AITER all-reduce fusion.
- Speculative decoding: natural adaptive EAGLE MTP, topk **1**, initial **7 steps / 8 draft tokens**, rejection sampling, and [adaptive_glm53.json](adaptive_glm53.json).
- Memory and concurrency: static fraction **0.85**, decode graph batch cap **64**, server max running request limit **64**, actual benchmark concurrency **8**.
- Workload: EvalScope random text, concurrency **8**, **64 measured requests** and **8 excluded warmups** per case; client seed **42**, temperature **0**, fixed output length (`ignore_eos=true`).
- Input length includes the shared prefix. [prefix_lengths.tsv](prefix_lengths.tsv) supplies the seed-42 calibration; actual cache is measured from server-reported cached prompt tokens.
- Output tok/s and Total tok/s are aggregate for all eight GPUs. Total tok/s includes prompt tokens, including cached tokens, plus output tokens. TTFT P90 is in seconds; TPOT mean and P90 are in milliseconds.
- Complete requires **64/64 successful requests**, exact output length, input length within **64 tokens** of target, and measured cache within **one percentage point** of target. Every row below passed these checks.

### 32K input

| ISL/OSL | Target cache | Actual cache | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success | Status   |
| ------- | -----------: | -----------: | -----------: | -------------: | ------------: | -----------: | ----------: | ------: | -------- |
| 32K/512 |           0% |        0.00% |         4.49 |          38.99 |         47.58 |       171.44 |    11143.47 |   64/64 | Complete |
| 32K/512 |          30% |       29.88% |         3.94 |          31.58 |         38.37 |       211.63 |    13756.01 |   64/64 | Complete |
| 32K/512 |          60% |       59.96% |         2.62 |          23.24 |         28.98 |       296.30 |    19259.20 |   64/64 | Complete |
| 32K/512 |          90% |       89.84% |         0.57 |          15.42 |         16.95 |       475.51 |    30907.87 |   64/64 | Complete |
| 32K/1K  |           0% |        0.00% |         4.46 |          24.20 |         29.90 |       282.18 |     9311.91 |   64/64 | Complete |
| 32K/1K  |          30% |       29.88% |         3.17 |          21.45 |         25.39 |       321.41 |    10606.54 |   64/64 | Complete |
| 32K/1K  |          60% |       59.96% |         1.91 |          16.85 |         20.62 |       418.07 |    13796.45 |   64/64 | Complete |
| 32K/1K  |          90% |       89.84% |         0.61 |          12.54 |         14.33 |       590.10 |    19473.18 |   64/64 | Complete |
| 32K/2K  |           0% |        0.00% |         2.47 |          15.76 |         20.94 |       447.16 |     7601.66 |   64/64 | Complete |
| 32K/2K  |          30% |       29.88% |         2.34 |          14.90 |         19.64 |       474.59 |     8068.05 |   64/64 | Complete |
| 32K/2K  |          60% |       59.96% |         1.19 |          12.69 |         15.70 |       558.74 |     9498.65 |   64/64 | Complete |
| 32K/2K  |          90% |       89.84% |         0.58 |          10.37 |         13.11 |       700.87 |    11914.85 |   64/64 | Complete |

### 64K input

| ISL/OSL | Target cache | Actual cache | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success | Status   |
| ------- | -----------: | -----------: | -----------: | -------------: | ------------: | -----------: | ----------: | ------: | -------- |
| 64K/512 |           0% |        0.00% |        14.27 |          71.64 |         97.45 |        89.50 |    11544.85 |   64/64 | Complete |
| 64K/512 |          30% |       29.98% |         7.48 |          57.06 |         70.12 |       113.96 |    14701.23 |   64/64 | Complete |
| 64K/512 |          60% |       59.96% |         6.16 |          38.21 |         51.59 |       170.38 |    21978.76 |   64/64 | Complete |
| 64K/512 |          90% |       89.94% |         1.80 |          19.41 |         22.75 |       357.95 |    46176.11 |   64/64 | Complete |
| 64K/1K  |           0% |        0.00% |         9.74 |          43.19 |         56.63 |       155.17 |    10085.95 |   64/64 | Complete |
| 64K/1K  |          30% |       29.98% |         7.17 |          34.46 |         42.91 |       193.82 |    12598.53 |   64/64 | Complete |
| 64K/1K  |          60% |       59.96% |         4.18 |          25.40 |         30.54 |       272.85 |    17734.95 |   64/64 | Complete |
| 64K/1K  |          90% |       89.94% |         1.23 |          15.27 |         17.89 |       476.82 |    30993.23 |   64/64 | Complete |
| 64K/2K  |           0% |        0.00% |         6.20 |          24.72 |         32.04 |       273.23 |     9016.62 |   64/64 | Complete |
| 64K/2K  |          30% |       29.98% |         5.82 |          22.05 |         28.94 |       310.82 |    10256.91 |   64/64 | Complete |
| 64K/2K  |          60% |       59.96% |         3.99 |          17.79 |         21.99 |       400.01 |    13200.27 |   64/64 | Complete |
| 64K/2K  |          90% |       89.94% |         1.39 |          11.90 |         15.47 |       607.82 |    20058.10 |   64/64 | Complete |

### 128K input

| ISL/OSL  | Target cache | Actual cache | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success | Status   |
| -------- | -----------: | -----------: | -----------: | -------------: | ------------: | -----------: | ----------: | ------: | -------- |
| 128K/512 |           0% |        0.00% |        36.97 |         151.68 |        219.30 |        40.20 |    10330.92 |   64/64 | Complete |
| 128K/512 |          30% |       29.98% |        25.23 |         122.98 |        155.69 |        51.51 |    13238.12 |   64/64 | Complete |
| 128K/512 |          60% |       59.96% |        16.08 |          81.26 |        104.95 |        77.51 |    19919.47 |   64/64 | Complete |
| 128K/512 |          90% |       89.99% |         4.50 |          31.62 |         40.87 |       208.04 |    53466.45 |   64/64 | Complete |
| 128K/1K  |           0% |        0.00% |        26.15 |          87.16 |        111.54 |        74.74 |     9641.46 |   64/64 | Complete |
| 128K/1K  |          30% |       29.98% |        18.51 |          69.64 |         89.42 |        94.17 |    12147.76 |   64/64 | Complete |
| 128K/1K  |          60% |       59.96% |        10.89 |          46.63 |         56.53 |       140.48 |    18122.56 |   64/64 | Complete |
| 128K/1K  |          90% |       89.99% |         3.18 |          21.98 |         28.14 |       317.99 |    41020.99 |   64/64 | Complete |
| 128K/2K  |           0% |        0.00% |        22.58 |          49.11 |         68.54 |       135.40 |     8800.82 |   64/64 | Complete |
| 128K/2K  |          30% |       29.98% |        15.75 |          40.16 |         53.05 |       167.84 |    10909.68 |   64/64 | Complete |
| 128K/2K  |          60% |       59.96% |         9.84 |          28.93 |         36.92 |       237.34 |    15427.36 |   64/64 | Complete |
| 128K/2K  |          90% |       89.99% |         2.94 |          16.41 |         20.33 |       437.02 |    28406.45 |   64/64 | Complete |

## Reproduction

Use the [evaluation guide](glm5.3-evaluation-guide.md) for environment setup and the recorded source revisions above. From `sglang/evaluation`, start a fresh server:

```bash
bash ./launch_glm5.3_blockscale.sh
```

After the server-ready message, run the full default matrix from the same directory in a second terminal.

```bash
case=glm5.3 OUT_DIR=runs/glm5.3_acc bash ./run_gsm8k_acc.sh
case=glm5.3 OUT_DIR=runs/glm5.3_perf bash ./run_prefix_cache_bench.sh
```
