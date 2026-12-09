## GLM-5.3 Blockscale Model Evaluation Guide on MI325X

**Docker image:** rocm/sgl-dev:v1.0.0-rocm10-mi30x-20261206

**Target model:**  [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3)

| Script                          | Purpose                                                |
| ------------------------------- | ------------------------------------------------------ |
| `launch_glm5.3_blockscale.sh` | Launch standard GLM-5.3 FP8 Blockscale, TP8            |
| `run_gsm8k_acc.sh`            | Run full GSM8K accuracy check with lm-eval             |
| `run_prefix_cache_bench.sh`   | Run the prefix-cache performance matrix with evalscope |
| `run_sglang_profile.sh`       | Run the sglang profiling via torch profiler            |

### 1. Start docker container

```
docker run -it --name glm-5.3-mi325x --ipc=host --network=host --privileged --security-opt seccomp=unconfined \
--cap-add=CAP_SYS_ADMIN --cap-add=SYS_PTRACE --device=/dev/kfd --device=/dev/dri --device=/dev/mem  
-v $HOME:/root/workspace -v /data/models:/models  rocm/sgl-dev:v1.0.0-rocm10-mi30x-20261206
```

### 2. Setup evaluation environment

Install the evaluation dependencies from this folder:

```bash
apt-get install -y jq
python3 -m pip install -r requirements.txt

# Clean up old sglang and aiter package
pip uninstall sglang sglang-kernel sgl-kernel amd-aiter
rm -rf /sgl-workspace/sglang /sgl-workspace/aiter

# Install sglang
cd /sgl-workspace
git clone https://github.com/sammysun0711/sglang -b glm5.3-blockscale-gfx942
cd sglang && pip install --upgrade pip && cd python/sglang/kernels/aot && rm -rf pyproject.toml && mv pyproject_rocm.toml pyproject.toml && python3 setup_rocm.py install
cd ../../../..  && rm -rf python/pyproject.toml && mv python/pyproject_other.toml python/pyproject.toml && pip install --no-deps --no-build-isolation -e "python[all_hip]"
cd ..

# Install aiter
git clone https://github.com/sammysun0711/aiter -b glm5.3-blockscale-gfx942
cd aiter
git submodule update --init 3rdparty/composable_kernel
pip install -e .
cd ..
```

### 3. Launch SGLang server

```bash
cd sglang/evaluation
./launch_glm5.3_blockscale.sh
```

Wait for the server-ready message, then run in terminal 2 from the same folder:

### 4. Run GSM8K accuracy verification

```bash
OUT_DIR=runs/glm5.3_gsm8k case=glm5.3 ./run_gsm8k_acc.sh
```

| Tasks | Version | Filter           | n-shot | Metric      |    | Value |    | Stderr (percentage points) |
| ----- | ------: | ---------------- | -----: | ----------- | -- | ----: | -- | --------------------------: |
| gsm8k |       3 | flexible-extract |      8 | exact_match | ↑ | 97.34 | ± |                     0.44 pp |
|       |         | strict-match     |      8 | exact_match | ↑ | 97.42 | ± |                     0.44 pp |

The completed the full performance matrix and scored **97.35% flexible-extract / 97.42% strict-match** on all 1319 GSM8K questions.

### 5. Run performance benchmark

```
OUT_DIR=runs/glm5.3_perf case=glm5.3 ./run_prefix_cache_bench.sh
```

Defaults performance reproduce the 36 reference cases per model:

- Input: **32768 / 65536 / 131072** tokens, including the shared prefix.
- Output: **512 / 1024 / 2048** tokens.
- Target cache: **0 / 30 / 60 / 90%**.
- Concurrency **8**, **64 measured requests**, **8 excluded warmups**.
- Random text, fixed seed **42**, temperature **0**, `ignore_eos=true`.

The unchanged GLM presets use `prefix_lengths.tsv`, which contains calibrated raw
prefix lengths from the completed runs. These compensate for text retokenization,
which otherwise made a raw 90% GLM prefix produce about 93.6% cache reuse. Seed 42
is fixed to preserve that calibration; an 8192-token / 30% smoke preset is included.

If you want to specifiy single ISL/OSL/Con (32768/512/8) test, you may use follow command:

```bash
MODEL_NAME=/models/GLM-5.3 TOKENIZER=/models/GLM-5.3 INPUT_LENGTHS=32768 OUTPUT_LENGTHS=512 \
CACHE_RATES="0" CONCURRENCY=8 NUMBER=64 WARMUP=8 OUT_DIR=runs/perf_results bash run_prefix_cache_bench.sh
```

Outputs: `performance.md`, `performance.csv`, and a directory per case containing its exact command, log, validation result, and native EvalScope
reports / request database. Reports accumulate after each case. Throughputs are aggregate for the serving instance; Total tok/s includes cached input tokens.

### 6. Run SGLang profiling

```bash
./run_sglang_profile.sh
```

### 7. Evaluation result reference:

Please refer to [glm5.3-blockscale-mi325x-performance-1209.md](glm5.3-blockscale-mi325x-performance-1209.md)
