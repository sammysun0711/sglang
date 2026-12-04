# 在 MI300X 上启用 MiMo-V2.6-Flash EP8 MegaMoE

2026-12-04 在单机 8 × MI300X（gfx942）上实测了 `MiMo-V2.6-Flash-MOPD`。全局 TP8、EP8，attention 为 DP2 × TP4，dense TP1。DFlash block size 为 8，draft 使用基线已有的 attention 和 KV 实现。本分支的 EP8 prefill 和 decode 启动脚本默认使用 MegaMoE。设置 `MOE_A2A_BACKEND=mori` 可切换到 MoRI。

## 集成到 fork

| 仓库 | 起点 | 本次实测代码 |
|---|---|---|
| SGLang | `mimo-opt-mxfp4-dflash` · `c5ff0ae200` | `mimo-v26-flash-ep8-megamoe-gfx942` · `a0afd348c5` |
| AITER | `integration/mimo-fp4-dflash` · `e595aec16c` | `mimo-v26-flash-ep8-megamoe-gfx942` · `e39ee532e` |

AITER 从 PR #8530 移植了 `4db4bdb0f^..fca78a10d` 共 30 个提交。该范围包含 `MegaMoEGfx942`、权重准备、main / large_M / small_M 三条路径及对应的多卡测试。旧基线还需要 `tensor_shim.current_stream_arg`，它使 FlyDSL kernel 在当前 HIP stream 上执行，包括 graph capture。该接口取自上游 `83476281f`，本地提交为 `6ff28c869`。上游 `2eb9ef365` 的 FlyDSL 0.5.3 构建和运行依赖位于本地 `e39ee532e`，kernel 使用该版本的原子操作和访存 API。MoRI 1.2.4 提供 rank 间通信的对称显存。 [AITER PR #8530](https://github.com/ROCm/aiter/pull/8530) · [算子接口](https://github.com/ROCm/aiter/blob/fca78a10d4267e2d0d2f25909f106d9b718a7c84/aiter/ops/flydsl/kernels/mega_moe_gfx942/mega_moe.py)

SGLang 源分支的三个提交 `a95324c5c6`、`c12fcb3fad`、`e8f5b1ec24` 提供 gfx942 适配。MiMo fork 的 runner 和 scheduler 接口早于该分支，本地移植补入 AITER MegaMoE hook（上游 `515f5be77e`）、独立 decode 路径（`4afae5568b`）和 graph 安全的 padding kernel（`15a6c3a2aa` 为本地提交）。`3e7063b74e` 连接权重加载和 MiMo 原有的 top-8 路由，`68704cd548` 接入 EP8 启动脚本，`a0afd348c5` 按实际 EP 输入形状校验容量。 [SGLang 源分支](https://github.com/sammysun0711/sglang/commits/tq/mega-a8w4-gfx942-pr/) · [MiMo forward](../../python/sglang/srt/models/mimo_v2.py) · [gfx942 适配器](../../python/sglang/srt/layers/moe/mega_moe_flydsl.py)

| 配置 | 加载专家权重 | Prefill | Decode / DFlash target verify |
|---|---|---|---|
| `SGLANG_MXFP4_TO_FP8_128BLOCK=0` · A8W4 | 对原生 MXFP4 权重执行 A16W4 preshuffle，`gate_up=False` 保留 gate/up 行序，然后调用 `prepare_weights` | `large_M` | 专用 `small_M` |
| `SGLANG_MXFP4_TO_FP8_128BLOCK=1` · A8W8 | 使用 fork 的加载时转换得到 FNUZ FP8 和 128×128 block scale，沿用已完成的 (16,16) preshuffle | `large_M` | `forward_small_m` 调用小容量 main kernel |

该模型的 `H=4096`、`I=2048`、256 个 routed experts、top-8 和 SiLU 符合 AITER 的 `eligible()` 条件。每个 EP rank 持有 32 个 routed experts。适配器在加载期按 EP 组、设备、量化和层形状共享对称缓冲区，在每层 forward 前绑定该层权重。TP4 切分后的 padding 行使用无效 expert id，空闲的 DP 仍参加相同的 collective。混合步骤中只要有 DP 执行 prefill，各 rank 就统一走 large_M。 [权重加载](../../python/sglang/srt/layers/quantization/fp8.py) · [gfx942 适配器](../../python/sglang/srt/layers/moe/mega_moe_flydsl.py)

已有这两个本地集成分支时，可直接使用各自的 worktree。若需把同一补丁栈带到基于上述起点的另一个 checkout，可用 Git 生成保留逐提交历史的补丁。以下命令从含集成分支的仓库导出，`git am -3` 在对应目标 checkout 中应用。

```bash
git -C /workspace/aiter format-patch --stdout e595aec16c..e39ee532e > /tmp/mimo-aiter.patch
git -C /workspace/sglang format-patch --stdout c5ff0ae200..mimo-v26-flash-ep8-megamoe-gfx942 > /tmp/mimo-sglang.patch
# 在对应 fork 基线上的工作分支执行
git -C "$TARGET_AITER" am -3 /tmp/mimo-aiter.patch
git -C "$TARGET_SGLANG" am -3 /tmp/mimo-sglang.patch
```

## 环境和启动

实测环境为 PyTorch `2.12.0+rocm7.14.1`、FlyDSL `0.5.3`、MoRI `1.2.4` 和 PyHIP `05142fb773`。沿用 MiMo ROCm 镜像中的 `sgl_kernel` 和模型依赖。新 checkout 先用 `git -C "$AITER_ROOT" submodule update --init --recursive` 准备构建依赖。在具有相同 ROCm 底座的 Python 环境中安装集成版 AITER 可执行 `python -m pip install flydsl==0.5.3` 和 `python -m pip install --no-build-isolation --no-deps -e "$AITER_ROOT"`。以下示例使用本机已配好的环境，并把两个源码 checkout 放在导入路径前面。

```bash
source /workspace/.venvs/mimo-ep8-megamoe/bin/activate
export SGLANG_ROOT=/workspace/sglang-mimo-ep8-megamoe
export AITER_ROOT=/workspace/aiter-mimo-ep8-megamoe
export AITER_META_DIR="$AITER_ROOT"
export AITER_JIT_DIR=/workspace/mimo-ep8-megamoe-results/jit
export PYTHONPATH="$SGLANG_ROOT/python:$AITER_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_PATH=/models/MiMo-V2.6-Flash-MOPD
export MOE_A2A_BACKEND=megamoe SERVER_HOST=127.0.0.1 SERVER_PORT=31684
cd "$SGLANG_ROOT/evaluation/mimo_v26_flash"
```

服务启动前可以用 AITER 自带的 8-rank FP32 参考测试验证两个专家格式，以下输入包含空 rank 和不等长 rank。

```bash
for quant in a8w4 a8w8; do
  OMP_NUM_THREADS=2 MORI_SHMEM_HEAP_SIZE=8G \
    python "$AITER_ROOT/op_tests/multigpu_tests/test_mega_moe_gfx942.py" \
      --model MiMo-V2.6-Flash --world 8 --quant "$quant" \
      --mtpr 128 --tokens 37,1,128,5,0,100,7,77
done
```

启动器设置 `SGLANG_USE_AITER=1` 和 `SGLANG_INT4_WEIGHT=0`。MoRI 对称堆默认 8 GiB，可用 `MORI_SHMEM_HEAP_SIZE` 指定容量。对应的 target CLI 为 `--tp-size 8 --dp-size 2 --enable-dp-attention --ep-size 8 --moe-dense-tp-size 1 --moe-a2a-backend megamoe --moe-runner-backend aiter`。DFlash draft 使用 `--speculative-moe-a2a-backend none`。

真实路由、真实 prefill 和实际 DFlash 接受率可以在同一服务上验证。以下为 A8W4，设置 `SGLANG_MXFP4_TO_FP8_128BLOCK=1` 即可切换到 A8W8。服务启动后，检查 `/server_info` 中的 `moe_a2a_backend=megamoe`，以及八个 rank 的 `AITER MegaMoEGfx942 a8w4 EP8` 或 `a8w8 EP8` 日志。

```bash
PERFORMANCE_MODE=0 SGLANG_MXFP4_TO_FP8_128BLOCK=0 SERVER_RANDOM_SEED=1234 \
SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR=4096 SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR=64 \
MAX_RUNNING_REQUESTS=64 TOKENIZER_WORKER_NUM=1 CHUNKED_PREFILL_SIZE=32768 \
CUDA_GRAPH_BS_DECODE="1 4 8 16 32" MEM_FRACTION_STATIC=0.55 SWA_FULL_TOKENS_RATIO=0.5 \
  bash ./launch_mimo_v26_flash_dp2_tp8_ep8_dpa_accuracy_baseline.sh \
    --context-length 32768 --max-total-tokens 131072
```

### 每个 EP rank 的容量

`SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR` 是 large_M 的**每个源 EP rank 的 token 行数**。`SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR` 是独立 decode 路径的同单位容量，设为 0 时 decode 使用 large_M。两者可独立设置。AITER 另行检查 kernel 可寻址范围和对称内存分配。

调度器复用 DP 同步中已经收集到的各组 token 数，以最繁忙的 DP 组为准。先将 decode 请求数按实际 target verify 宽度展开，再除以 attention TP 数并向上取整。一个空闲 rank 需要一行哨兵。`max_running_requests` 可沿用运行时估算。Graph 捕获按 runner 最终选中的最大 bucket 单独检查。实际步超出容量时，所有参与 rank 在进入 MegaMoE collective 前报告所需行数和对应的环境变量。top-8 路由影响接收端工作量，每个输入 token 在源 rank 容量中计一次。 [调度器](../../python/sglang/srt/managers/scheduler_components/dp_attn.py) · [容量检查](../../python/sglang/srt/server_args.py) · [Graph bucket 检查](../../python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py)

| TP8 / DP2 / attention TP4 下的输入 | 每个源 EP rank 需要的行数 |
|---|---:|
| 全局 prefill chunk 32,768，单 DP 实际收到 16,384 tokens | 16,384 / 4 = **4,096** |
| 两个 DP 分别处理 257 和 12 个 DFlash8 请求 | ceil(max(257, 12) × 8 / 4) = **514** |
| 实际捕获的最大 bucket 为 257 或 260 个 DFlash8 请求 | 分别为 **514** 或 **520** |

独立 decode 服务实测使用 `MTPR=128`、`DECODE_MTPR=514`，实际捕获的最大 bucket 为 257。相关回归测试 209 项通过，覆盖不均匀 DP、混合步骤、关闭小容量路径和 graph padding。 [容量回归测试](../../test/registered/unit/layers/moe/test_gfx942_mega_moe.py)

## 精度

在同一提交上分别重启 A8W4 和 A8W8 服务，使用真实路由、真实 KV 和实际 DFlash 接受。EvalScope 1.11.0、GSM8K main 完整测试集、4-shot、评测 seed 12345、客户端 batch 32。接受长度为两个 DP worker 报告值的算术平均，包含 bonus token。 [评测入口](../run_evalscope_gsm8k_accuracy.py)

| 专家精度 | GSM8K 4-shot | 准确率 | API 错误 | DFlash 平均接受长度 |
|---:|---:|---:|---:|---:|
| A8W4 | 1,286 / 1,319 | 97.50% | 0 | 5.505 |
| A8W8 | 1,287 / 1,319 | 97.57% | 0 | 5.543 |

精度复测的服务上限为 context 32,768、full KV 131,072 和全局请求数 64，`MTPR=4096`、`DECODE_MTPR=64`。运行服务后使用以下命令进行全量测试。

```bash
DATASET_DIR=/workspace/sglang/evaluation/evalscope_cache EVALSCOPE_BIN=/workspace/.venvs/evalscope-1.11.0-py312-mimo-ep8/bin/evalscope \
BASE_URL=http://127.0.0.1:31684/v1 LIMIT=all EVAL_BATCH_SIZE=32 \
  python "$SGLANG_ROOT/evaluation/run_evalscope_gsm8k_accuracy.py"
```

## 10 档 prefill 与 H200

A8W8、真实 prefill、fake expert routing、OSL 1，使用 `customer_pressure`。4K 点预热 16 个请求，其余各预热 4 个。输入吞吐取客户端正式窗口的总输入 tokens 除以耗时，TTFT 取客户端算术平均。H200 取此前客户单机实测值，prefill 分母按本机基线工作区归档的 `/workspace/sglang/evaluation/mimo_v26_flash/megamoe/h200_prefill.png` 逐行核对，取图中的 GM403 列，原图 SHA-256 为 `cab4c5d5ba3397b74dc0859405307d48791cd3c50e1cf82f420e8bedbdf66d04`。请求量和并发与 fork 既有 EP8 测试一致。 [PR #43](https://github.com/sammysun0711/sglang/pull/43) · [PR #54](https://github.com/sammysun0711/sglang/pull/54) · [Prefill 矩阵脚本](../run_benchmark_mimo_pro_prefill.sh)

| ISL | 全局并发 | 正式请求 | MI300X 输入 tok/s | H200 输入 tok/s | MI300X/H200 | MI300X TTFT (ms) | H200 TTFT (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 96 | 1,536 | 129,628.18 | 128,384 | 100.97% | 2,920.7 | 2,996.0 |
| 8,192 | 48 | 1,024 | 127,436.87 | 128,273 | 99.35% | 3,014.8 | 3,017.8 |
| 16,384 | 32 | 512 | 123,409.59 | 125,119 | 98.63% | 4,133.1 | 4,105.0 |
| 32,768 | 32 | 256 | 111,487.01 | 116,753 | 95.49% | 8,834.8 | 8,524.0 |
| 65,536 | 32 | 128 | 94,944.90 | 102,440 | 92.68% | 19,413.6 | 18,187.0 |
| 131,072 | 16 | 64 | 73,409.71 | 78,464 | 93.56% | 25,467.2 | 23,943.0 |
| 262,144 | 8 | 32 | 51,046.02 | 59,510 | 85.78% | 37,236.6 | 32,007.5 |
| 524,288 | 4 | 16 | 29,666.68 | 37,278 | 79.58% | 66,082.2 | 52,813.5 |
| 786,432 | 4 | 10 | 23,333.01 | 27,814 | 83.89% | 121,449.0 | 101,892.8 |
| 1,048,000 | 4 | 8 | 18,443.79 | 22,130 | 83.34% | 199,180.5 | 165,892.1 |

10 档共完成 3,586/3,586 个请求，逐点 MI300X/H200 吞吐比的等权平均为 **91.33%**。正式窗口累计处理 81,260,032 个输入 tokens。

## 10 档 decode 与 H200

A8W4、独立 decode 服务、fake KV transfer、fake expert routing、OSL 1,024，模拟 DFlash 接受长度 3.5。每档预热 32 个请求，正式请求数为全局并发的四倍。沿用 fork PR #48 的统计方法，在预热结束后的服务器日志中，对 DP0、DP1 分别保留 `#running-req == C/2` 的样本。每步输出吞吐按 `3.5 / 当步接受长度` 归一化，使用仓库分析器的 首尾裁剪、IQR 过滤和中位数。两路中位数之和是表中的节点输出吞吐，单 DP 的 TPOT 为 `1000 × (C/2) / 该 DP 的吞吐中位数`。客户端 JSONL 中另存了包括爬升和收尾的全程 `output_throughput`。H200 节点吞吐取自 PR #48 中相同并发的行，TPOT 取客户归档 `h200_decode.png` 的 GM403 列。 [PR #48](https://github.com/sammysun0711/sglang/pull/48) · [Decode 矩阵脚本](../run_benchmark_mimo_pro_decode_fake_prefill_matrix.sh) · [分析器](../analyze_server_output_throughput.py)

| ISL | 全局并发 | 正式请求 | MI300X 输出 tok/s | H200 输出 tok/s | MI300X/H200 | MI300X TPOT DP0 / DP1 (ms) | H200 TPOT (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 2,048 | 25,954.23 | 26,524 | 97.85% | 19.73 / 19.73 | 19.30 |
| 8,192 | 512 | 2,048 | 25,189.22 | 26,000 | 96.88% | 20.32 / 20.33 | 19.69 |
| 16,384 | 480 | 1,920 | 23,830.98 | 24,324 | 97.97% | 20.14 / 20.14 | 19.73 |
| 32,768 | 416 | 1,664 | 21,193.37 | 21,061 | 100.63% | 19.63 / 19.63 | 19.75 |
| 65,536 | 304 | 1,216 | 17,017.94 | 15,499 | 109.80% | 17.86 / 17.86 | 19.61 |
| 131,072 | 192 | 768 | 11,912.67 | 11,475 | 103.81% | 16.12 / 16.12 | 16.73 |
| 262,144 | 80 | 320 | 6,806.87 | 6,983 | 97.48% | 11.75 / 11.75 | 11.46 |
| 524,288 | 48 | 192 | 3,998.64 | 4,339 | 92.16% | 12.00 / 12.00 | 11.06 |
| 786,432 | 24 | 96 | 2,660.62 | 2,396 | 111.04% | 9.02 / 9.02 | 10.02 |
| 1,040,000 | 24 | 96 | 2,213.25 | 2,331 | 94.95% | 10.85 / 10.84 | 10.30 |

10 档共完成 10,368/10,368 个请求，逐点 MI300X/H200 吞吐比的等权平均为 **100.26%**。累计生成 10,616,832 个 tokens，两个 DP 的 TPOT 都在 25 ms 以内的点为 **10/10**。其中 4/10 档的节点吞吐超过 H200，最慢一档的单 DP TPOT 为 20.33 ms。每档每个 DP 经筛选保留 594–819 个满 batch 样本。

### 测量窗口

每秒采样每卡显存驻留至少 128 MiB 的其他 KFD 进程，记录 CU 占用和 SDMA 计数。Prefill 的 32K、512K、768K、1M 因首轮观测到其他计算活动而复测，按外部活动的采样比例选用正式窗口。选用的 512K 窗口仍有 1/283 次采样观察到外部 CU 活动，1M 有 2/454 次，两行比值包含共享负载的影响。其余 8 档 prefill 和全部 10 档 decode 的选用窗口均未采到外部 CU 或 SDMA 活动。

本机原始记录位于 `/workspace/mimo-ep8-megamoe-results/matrix-20261204/`。每档保存客户端 JSONL 和测量窗口，decode 各档另有两份 DP 分析 JSON 及对应的服务器日志片段。历次复测记录保存在 `prefill/contended/`，20 档汇总在 `summary.json`。

## 复现性能矩阵

在使用上述环境的独立终端启动服务，每次只保留一个 EP8 服务。以下命令与测量的量化、容量和调度配置对应。Prefill 的 full KV 上限为每 DP 3,145,728 tokens。共享节点上的这次 prefill 启动允许显存余量不均，分配预算按 TP 组最小可用显存计算。独立 decode 使用 2 GiB MoRI 对称堆，每个 DP 实际分配 12,861,440 个 full KV 槽和 192,896 个 SWA KV 槽。

```bash
# Prefill 性能服务
PERFORMANCE_MODE=1 SGLANG_MXFP4_TO_FP8_128BLOCK=1 SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR=4096 \
SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR=192 CHUNKED_PREFILL_SIZE=32768 \
MAX_RUNNING_REQUESTS=192 MEM_FRACTION_STATIC=0.75 SWA_FULL_TOKENS_RATIO=0.03 \
SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0 SERVER_RANDOM_SEED=12345 OMP_NUM_THREADS=2 \
  bash ./launch_mimo_v26_flash_dp2_tp8_ep8_dpa_accuracy_baseline.sh --max-total-tokens 3145728
```

```bash
# 独立 decode 性能服务
MORI_SHMEM_HEAP_SIZE=2G SGLANG_MXFP4_TO_FP8_128BLOCK=0 SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR=128 \
SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR=514 MAX_RUNNING_REQUESTS=514 \
MEM_FRACTION_STATIC=1.07 SWA_FULL_TOKENS_RATIO=0.015 SERVER_RANDOM_SEED=12345 OMP_NUM_THREADS=2 \
  bash ./launch_mimo_v26_flash_dp2_tp8_ep8_dpa_decode_fake_prefill_baseline.sh
```

客户端使用同一 ShareGPT 快照，随机种子为 12345。在客户端终端中设置对应路径和端口。Prefill 客户端使用 `TOKENIZE_PROMPT=0`，decode 使用脚本内置的显式 token IDs。两套 preset 的最后一档 ISL 分别为 1,048,000 和 1,040,000。

```bash
export HOST=127.0.0.1 PORT=31684 MODEL=/models/MiMo-V2.6-Flash-MOPD
export DATASET_PATH=/root/.cache/huggingface/hub/datasets--anon8231489123--ShareGPT_Vicuna_unfiltered/snapshots/192ab2185289094fc556ec8ce5ce1e8e587154ca/ShareGPT_V3_unfiltered_cleaned_split.json
export OUT=/tmp/mimo-ep8-bench
mkdir -p "$OUT/prefill" "$OUT/decode"
cd "$OUT/prefill"
BENCHMARK_PRESET=customer_pressure TOKENIZE_PROMPT=0 LOG_DIR="$PWD" \
  bash "$SGLANG_ROOT/evaluation/run_benchmark_mimo_pro_prefill.sh" --output-file "$PWD/client.jsonl"

# 启动独立 decode 服务后
cd "$OUT/decode"
BENCHMARK_PRESET=mimo_v26_flash WARMUP_REQUESTS=32 PROMPT_WAVES=4 OUTPUT_TOKENS=1024 LOG_DIR="$PWD" \
  bash "$SGLANG_ROOT/evaluation/run_benchmark_mimo_pro_decode_fake_prefill_matrix.sh"
```

可用 `TOKEN_LIST_OVERRIDE=4096` 单跑一个 prefill 点，或用 `CASE_SPECS='4096|4096|4k|512'` 单跑对应 decode 点。对每个 decode 点，分别保存从客户端打印 `Warmup completed` 到该点结束时的 server.log 字节区间。以下命令以 4K 点的独立日志为例，其他点将 `--target-bs` 改为各自的单 DP 并发。

```bash
for dp in 0 1; do
  python "$SGLANG_ROOT/evaluation/analyze_server_output_throughput.py" "$CASE_SERVER_LOG" \
    --dp-rank "$dp" --target-bs 256 --exact-bs --normalize-accept-len 3.5 \
    --per-round --drift-check --min-tps 40 --max-tpot 25 --output json
done
```
