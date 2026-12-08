#!/usr/bin/env bash
# Model-agnostic EvalScope matrix; the two GLM cases are convenience presets.
set -euo pipefail
export LC_ALL=C
WORK_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# /flush_cache requires the admin key once one is configured on the server.
if [[ -z "${SGLANG_ADMIN_API_KEY:-}" && -s "$WORK_DIR/.sglang-admin-key" ]]; then
  SGLANG_ADMIN_API_KEY=$(<"$WORK_DIR/.sglang-admin-key")
fi
ADMIN_HEADER=''
if [[ -n "${SGLANG_ADMIN_API_KEY:-}" ]]; then
  ADMIN_HEADER="Authorization: Bearer $SGLANG_ADMIN_API_KEY"
fi
die() { printf '%s\n' "$*" >&2; exit 1; }
# A positional model takes precedence over the optional case=... environment value.
case "${1:-${case:-glm5.3}}" in
  glm5.3) DEFAULT_MODEL=glm-5.3; DEFAULT_TOKENIZER=/models/GLM-5.3 ;;
  -h|--help) echo 'Usage: [URL=... OUT_DIR=... INPUT_LENGTHS="..." OUTPUT_LENGTHS="..." CACHE_RATES="..."] bash run_prefix_cache_bench.sh [glm5.3]; alternatively: case=glm5.3 ./run_prefix_cache_bench.sh'; exit 0 ;;
  *) die 'Unknown preset. Use glm5.3; override MODEL_NAME and TOKENIZER for another model.' ;;
esac
[[ $# -le 1 ]] || die 'Use environment variables for settings; see README.md.'
MODEL_NAME=${MODEL_NAME:-$DEFAULT_MODEL}
TOKENIZER=${TOKENIZER:-$DEFAULT_TOKENIZER}
# Reuse calibrated prefixes only for the unchanged GLM preset. For other models,
# default to raw token fractions; PREFIX_TABLE can supply model-specific calibration.
DEFAULT_PREFIX_TABLE=''
if [[ "$MODEL_NAME" == "$DEFAULT_MODEL" && "$TOKENIZER" == "$DEFAULT_TOKENIZER" ]]; then
  DEFAULT_PREFIX_TABLE="$WORK_DIR/prefix_lengths.tsv"
fi
PREFIX_TABLE=${PREFIX_TABLE-$DEFAULT_PREFIX_TABLE}
CACHE_TOLERANCE=${CACHE_TOLERANCE:-1}
FLUSH_CACHE=${FLUSH_CACHE:-1}
URL=${URL:-http://127.0.0.1:30001}; URL=${URL%/}
INPUT_LENGTHS=${INPUT_LENGTHS:-32768 65536 131072}
OUTPUT_LENGTHS=${OUTPUT_LENGTHS:-512 1024 2048}
CACHE_RATES=${CACHE_RATES:-0 30 60 90}
CONCURRENCY=${CONCURRENCY:-8}
NUMBER=${NUMBER:-64}
WARMUP=${WARMUP:-$CONCURRENCY}
OUT_DIR=${OUT_DIR:-$WORK_DIR/runs/${MODEL_NAME}_perf_$(date -u +%Y%m%dT%H%M%S)}
DRY_RUN=${DRY_RUN:-0}
read -r -a INPUTS <<< "$INPUT_LENGTHS"
read -r -a OUTPUTS <<< "$OUTPUT_LENGTHS"
read -r -a CACHES <<< "$CACHE_RATES"
for n in "${INPUTS[@]}" "${OUTPUTS[@]}" "$CONCURRENCY" "$NUMBER"; do
  [[ "$n" =~ ^[1-9][0-9]*$ ]] || die 'Lengths, concurrency and request count must be positive integers.'
done
for n in "${CACHES[@]}" "$WARMUP"; do
  [[ "$n" =~ ^(0|[1-9][0-9]*)$ ]] || die 'Cache rates and warmup must be nonnegative integers.'
done
[[ -n "$INPUT_LENGTHS" && -n "$OUTPUT_LENGTHS" && -n "$CACHE_RATES" ]] || die 'Matrix lists must not be empty.'
[[ "$CACHE_TOLERANCE" =~ ^(0|[1-9][0-9]*)(\.[0-9]+)?$ ]] || die 'CACHE_TOLERANCE must be a nonnegative percentage-point value.'

if [[ "$DRY_RUN" != 1 ]]; then
  for tool in curl jq evalscope; do command -v "$tool" >/dev/null || die "Missing command: $tool"; done
  [[ ! -e "$OUT_DIR" ]] || die "Output already exists; choose a new OUT_DIR: $OUT_DIR"
  for rate in "${CACHES[@]}"; do
    if (( rate > 0 )); then
      curl -fsS --max-time 10 --header @- "$URL/server_info" <<< "$ADMIN_HEADER" \
        | jq -e '.enable_cache_report == true' >/dev/null \
        || die 'Nonzero cache cases require a server launched with --enable-cache-report.'
      break
    fi
  done
  mkdir -p "$OUT_DIR"; OUT_DIR=$(cd "$OUT_DIR" && pwd)
  printf '%s\n' 'input_tokens,output_tokens,target_cache_pct,actual_cache_pct,ttft_p90_s,tpot_mean_ms,tpot_p90_ms,output_tok_s,total_tok_s,success,requests,valid' > "$OUT_DIR/performance.csv"
  printf '# %s performance\n\nConcurrency %s; %s measured requests; %s excluded warmups; seed 42. Throughput is aggregate for the serving instance. Cache tolerance: %s percentage points.\n\n' "$MODEL_NAME" "$CONCURRENCY" "$NUMBER" "$WARMUP" "$CACHE_TOLERANCE" > "$OUT_DIR/performance.md"
  printf '%s\n' '| ISL/OSL | Target cache | Actual cache | TTFT P90 (s) | TPOT mean (ms) | TPOT P90 (ms) | Output tok/s | Total tok/s | Success | Valid |' '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|' >> "$OUT_DIR/performance.md"
fi

for ISL in "${INPUTS[@]}"; do
  for OSL in "${OUTPUTS[@]}"; do
    for CACHE in "${CACHES[@]}"; do
      (( CACHE < 100 )) || die 'Cache rates must be below 100.'
      PREFIX=$((ISL * CACHE / 100))
      if (( CACHE > 0 )) && [[ -n "$PREFIX_TABLE" ]]; then
        PREFIX=$(awk -v i="$ISL" -v c="$CACHE" '$1 == i && $2 == c {print $3}' "$PREFIX_TABLE")
        [[ "$PREFIX" =~ ^[0-9]+$ ]] || die "No calibrated prefix for $ISL tokens / $CACHE% in $PREFIX_TABLE. Set PREFIX_TABLE= to use raw fractions."
      fi
      (( PREFIX < ISL )) || die 'Prefix must be shorter than the total input.'
      CASE_DIR="$OUT_DIR/isl${ISL}_osl${OSL}_cache${CACHE}"
      CMD=(evalscope perf --url "$URL/v1/chat/completions" --model "$MODEL_NAME"
        --api openai --dataset random --parallel "$CONCURRENCY" --number "$NUMBER"
        --min-prompt-length "$((ISL-PREFIX))" --max-prompt-length "$((ISL-PREFIX))"
        --prefix-length "$PREFIX" --max-tokens "$OSL" --min-tokens "$OSL"
        --extra-args '{"ignore_eos": true}' --temperature 0 --seed 42 --warmup-num "$WARMUP"
        --no-timestamp --name results --log-every-n-query 10 --read-timeout 1800
        --tokenizer-path "$TOKENIZER" --outputs-dir "$CASE_DIR")
      if [[ "$DRY_RUN" == 1 ]]; then printf '%q ' "${CMD[@]}"; printf '\n'; continue; fi
      mkdir "$CASE_DIR"
      printf '%q ' "${CMD[@]}" > "$CASE_DIR/command.sh"; printf '\n' >> "$CASE_DIR/command.sh"
      if [[ "$FLUSH_CACHE" == 1 ]]; then
        curl -fsS --max-time 40 --header @- -X POST "$URL/flush_cache?timeout=30" \
          > "$CASE_DIR/cache_flush.txt" <<< "$ADMIN_HEADER"
      fi
      printf '\nRunning %s/%s, target cache %s%% (raw prefix %s)\n' "$ISL" "$OSL" "$CACHE" "$PREFIX"
      "${CMD[@]}" 2>&1 | tee "$CASE_DIR/evalscope.log"
      RESULT_DIR="$CASE_DIR/results/parallel_${CONCURRENCY}_number_${NUMBER}"
      jq -n --argjson isl "$ISL" --argjson osl "$OSL" --argjson cache "$CACHE" --argjson number "$NUMBER" --argjson tolerance "$CACHE_TOLERANCE" \
        --slurpfile s "$RESULT_DIR/benchmark_summary.json" --slurpfile p "$RESULT_DIR/benchmark_percentile.json" --slurpfile w "$RESULT_DIR/workload_throughput.json" '
        $s[0] as $s | ($p[0] | map({key: .Percentiles, value: .}) | from_entries) as $p |
        ($w[0].rows | map({key: .metric, value: .overall}) | from_entries) as $w |
        (if $w["Total Prompt tok/s"] > 0 then 100 * $w["Cached Prompt tok/s"] / $w["Total Prompt tok/s"] else error("No measured prompt usage") end) as $actual |
        {input_tokens:$isl, output_tokens:$osl, target_cache_pct:$cache, actual_cache_pct:$actual, cache_tolerance_pp:$tolerance,
         ttft_p90_s:($p["90%"]["TTFT (ms)"]/1000), tpot_mean_ms:$s["Avg TPOT (ms)"],
         tpot_p90_ms:$p["90%"]["TPOT (ms)"], output_tok_s:$s["Output Throughput (tok/s)"],
         total_tok_s:$s["Total Throughput (tok/s)"], success:$s["Success Requests"], requests:$number,
         valid:($s["Total Requests"]==$number and $s["Success Requests"]==$number and $s["Failed Requests"]==0
           and $p.min["Output tokens"]==$osl and $p.max["Output tokens"]==$osl
           and (($p.min["Input tokens"]-$isl)|fabs)<=64 and (($p.max["Input tokens"]-$isl)|fabs)<=64
           and (($actual-$cache)|fabs)<=$tolerance)}' > "$CASE_DIR/result.json"
      jq -r '[.input_tokens,.output_tokens,.target_cache_pct,.actual_cache_pct,.ttft_p90_s,.tpot_mean_ms,.tpot_p90_ms,.output_tok_s,.total_tok_s,.success,.requests,.valid] | @csv' "$CASE_DIR/result.json" >> "$OUT_DIR/performance.csv"
      IFS=$'\t' read -r ACTUAL TTFT MEAN P90 TOK TOTAL OK VALID < <(jq -r '[.actual_cache_pct,.ttft_p90_s,.tpot_mean_ms,.tpot_p90_ms,.output_tok_s,.total_tok_s,.success,.valid] | @tsv' "$CASE_DIR/result.json")
      printf '| %s/%s | %s%% | %.2f%% | %.2f | %.2f | %.2f | %.2f | %.2f | %s/%s | %s |\n' "$ISL" "$OSL" "$CACHE" "$ACTUAL" "$TTFT" "$MEAN" "$P90" "$TOK" "$TOTAL" "$OK" "$NUMBER" "$VALID" >> "$OUT_DIR/performance.md"
      jq -e '.valid' "$CASE_DIR/result.json" >/dev/null || die "Workload validation failed: $CASE_DIR/result.json"
    done
  done
done
[[ "$DRY_RUN" == 1 ]] || printf '\nReport: %s/performance.md\n' "$OUT_DIR"
