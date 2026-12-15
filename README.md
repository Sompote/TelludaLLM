# TelludaLLM

TelludaLLM runs **Qwen4-35B-A3B** on a 2019 Intel MacBook Pro with 32 GB of RAM and an 8 GB AMD Radeon Pro 5500M. The build compiles llama.cpp’s `ggml-cuda` backend to PTX. [Telluda](https://github.com/Sompote/Telluda) translates those kernels into Metal shaders so the Radeon can execute them.

[Results](#checked-results) · [Quick start](#quick-start) · [Execution modes](#execution-modes) · [Workflow](#qwen4-inference-workflow) · [Memory](#how-telluda-manages-memory) · [Build](#build-and-dependencies)

## Checked results

**Six CPU workers and ten GPU blocks averaged 9.50 decode tokens/s** in the [15 December 2026 IQ2 benchmark](bench/RESULTS.md#fresh-iq2-benchmark). The quick start uses `MODE=workers`. Fusing the expert gate, up projection and SwiGLU activation showed no clear speed advantage in this short test.

| Mode | Decode tokens/s by request | Mean decode tokens/s | End-to-end tokens/s |
|---|---:|---:|---:|
| [`workers`](bench/checked/iq2-fresh-ab/workers-6-10.log) | 9.43, 9.58 | **9.50** | 6.85 |
| [`fused`](bench/checked/iq2-fresh-ab/fused-6-10.log) | 9.34, 9.43 | 9.38 | 6.75 |

Each mode generated two 32-token responses to the same 25-token prompt in one server slot. The macOS CPU speed limit was 100% before and after each request. The mean uses the unrounded rates for 31 decode steps per response. [End-to-end throughput](bench/checked/iq2-fresh-ab/batches.jsonl) includes prompt processing and HTTP overhead.

In the [reverse-order run](bench/RESULTS.md#reverse-order), the CPU speed limit fell during generation, so the table excludes that run. Across both orders, all eight responses matched the IQ2 CPU reference byte for byte and all 16 GPU kernel checks passed. Sustained performance remains unmeasured. The 15 tokens/s target remains open.

### Earlier IQ2 scheduling and repacking tests

| Mode | CPU scheduling | Decode tokens/s | Mean tokens/s |
|---|---|---:|---:|
| [`resident`](bench/checked/iq2-queue-ab/results.jsonl) | Standard llama.cpp | 6.20, 8.63 | 7.42 |
| [`workers`](bench/checked/iq2-queue-ab/results.jsonl) | Shared queue for expert projections | 8.39, 9.05 | 8.72 |
| [`repacked`](bench/checked/iq2-repack-host/results.jsonl) | Shared queue with 378 MiB of repacked weights | 8.42, 9.00 | 8.71 |

All six responses matched the IQ2 CPU reference. Each used six CPU threads, ten complete GPU blocks, one server slot and the same 25-token prompt. The first token came from prompt processing. The rate covers the remaining 31 greedy decode steps. macOS reported a 100% CPU speed limit at each measurement boundary. The [worker comparison](bench/RESULTS.md#parallel-cpu-workers) and [repacking experiment](bench/RESULTS.md#cpu-weight-repacking) ran separately. Two responses per mode and substantial baseline variation limit conclusions about speedups.

### Earlier comparison with six GPU blocks

The [placement tests](bench/RESULTS.md#resident-gpu-blocks) explain the change from six to ten blocks for IQ2. The following runs used six blocks for both quantizations under much lower CPU speed limits. Compare rates within each experiment.

| Quantization | GGUF size | GPU model buffer | CPU tokens/s | Telluda tokens/s | Telluda text match |
|---|---:|---:|---:|---:|---|
| [UD-IQ2_XXS](bench/checked/quant2/results.jsonl) | 23.40 GB | 2,110 MiB | 3.81, 3.35 | 3.48, 3.52 | 2 of 2 |
| [UD-IQ3_XXS](bench/checked/quant3-repeat/results.jsonl) | 28.74 GB | 2,795 MiB | 1.83, 2.67 | 2.25 | 0 of 1 |

The table uses `MODE=resident` for Telluda and excludes the [initial IQ3 trial](bench/checked/quant3/results.jsonl) that overlapped the IQ2 download. Each run used one slot, eight threads, a 25-token prompt and greedy decoding. Prompt processing produced the first token. The reported rate covers the remaining 31 decode steps. A text mismatch stopped the IQ3 repeats.

The CPU speed limit ranged from 20% to 27% during the tests. IQ2 reduced estimated active weight data per step by 23.2%, but load, throttling and the small sample limit the comparison. The IQ2 and IQ3 CPU responses also differed. One prompt cannot establish model quality. See the [quantization analysis and raw runs](bench/RESULTS.md#two-bit-versus-three-bit-qwen4).

> [!WARNING]
> The AMD GPU returned incorrect results in late tests on 14 December. Those GPU timings are invalid. The [benchmark log](bench/RESULTS.md#telluda-after-restart-15-december-2026) separates the later checked runs. An earlier IQ3 result of 7.57 tokens/s passed the kernel checks but differed from the CPU text.

## Quick start

Run these commands from the repository root after [building the local dependencies](#build-and-dependencies). Download both shards of [IQ2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ2_XXS) or [IQ3](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ3_XXS) into the same directory. The launcher defaults to IQ3 under `~/models/qwen4-35b/UD-IQ3_XXS/`.

To use IQ2, set `QWEN_MODEL` to the first shard. Adjust the path to match your installation.

```sh
export QWEN_MODEL="$HOME/models/qwen4-35b/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
python3 llm/fast/build.py --workers
MODE=workers T=6 FA=off bench/mtp/serve.sh -np 1 --poll 10
```

Once the server is ready, send the fixed prompt from a second terminal. The third argument saves the generated text.

```sh
python3 bench/mtp/ask.py 8099 32 response.txt
```

To return to the default model, stop the server and run `unset QWEN_MODEL` in its terminal. To run on the CPU, use `MODE=cpu FA=off bench/mtp/serve.sh -np 1 --poll 10`.

### Reproduce the fused MoE comparison

Stop the interactive server first to release GPU memory. With the IQ2 path still exported, use the [saved CPU reference](bench/checked/quant2/cpu-8-10-0.txt) for the fixed prompt.

```sh
llm/fast/test_workers.sh
python3 bench/mtp/check.py bench/checked/new-iq2-fusion --modes workers fused \
  --threads 6 --fa off --poll 10 --repeats 2 --cooldown 120 \
  --reference bench/checked/quant2/cpu-8-10-0.txt
```

The [kernel test](llm/fast/test_workers.sh) compares the worker plugin with the original CPU backend. The full-model benchmark checks that fusion activates only in `fused` mode. It waits up to 120 seconds before each request for the CPU speed limit to recover. If the wait expires, it still records the request. Inspect `cpu_limit` in `results.jsonl` before comparing speeds. See the [two-order benchmark instructions](bench/RESULTS.md#reproduction) to repeat both runs.

### Reproduce the worker comparison

To isolate the worker queue, compare `resident` and `workers` with fusion disabled in both modes.

```sh
python3 bench/mtp/check.py bench/checked/new-workers --modes resident workers \
  --threads 6 --fa off --poll 10 --repeats 2 --cooldown 0 \
  --reference bench/checked/quant2/cpu-8-10-0.txt
```

### Reproduce the quantization comparison

Keep the same `QWEN_MODEL` setting for the CPU and Telluda runs. The [benchmark](bench/mtp/check.py) starts its own server on port 18099. Choose a fresh output directory for each quantization.

```sh
RESIDENT_BLOCKS=6 python3 bench/mtp/check.py bench/checked/new-comparison \
  --modes cpu resident --fa off --poll 10 --repeats 2 --cooldown 0
```

The benchmark warms up with four tokens and records the CPU speed limit, server log, generated text and timings. It runs the [SSM convolution check](llm/kt/ssm.c) before and after each timed GPU request. A kernel failure stops the run. A text mismatch skips further repeats for that mode and produces a nonzero exit status after the remaining modes finish.

The [saved logs](bench/checked/) use `$HOME` and `$IQ2_DIR` in place of machine-specific paths. The generated responses are preserved byte for byte.

The command above reproduces the no-wait protocol. Omit `--cooldown 0` to wait up to 120 seconds for the CPU speed limit to recover to 100% before each request. Check `pmset -g therm` when interpreting timings.

## Execution modes

Choose a mode through the `MODE` variable in [serve.sh](bench/mtp/serve.sh). Qwen4 routes each token to eight of 256 experts in each of 40 active blocks. The optional prediction block is inactive in these runs.

| Mode | Placement and purpose |
|---|---|
| `cpu` | CPU reference for the selected GGUF files. |
| `resident` | The Radeon runs the final ten IQ2 blocks or six IQ3 blocks and the output layer. The CPU runs the earlier blocks. |
| `workers` | Uses the same placement as `resident` and [shares CPU expert work](#parallel-cpu-workers) across the llama.cpp thread pool. |
| `fused` | Experimental [CPU gate, up and SwiGLU fusion](bench/RESULTS.md#fused-cpu-expert-projections) for single-token IQ2_XXS and IQ2_XS expert pairs. Rebuild the worker plugin before use. |
| `repacked` | Uses the worker queue and [repacks eligible CPU weights](bench/RESULTS.md#cpu-weight-repacking) for vector operations. Experimental. |
| `experts` | Radeon evaluates the selected experts in all 40 blocks. The CPU manages a cache of expert weights on the GPU. |
| `gpu` (default) | Radeon runs dense operations and routing. CPU evaluates the routed experts. |
| `direct` | Uses the default placement with direct 8-bit and 16-bit loads in Telluda. |
| `router` | Moves router projections to the CPU alongside the experts and enables direct loads. |
| `control` / `stream` | Use the CPU router and disable weight repacking. Only `stream` reuses the duplicate activation read. Both require the [scheduler build](#telluda-transfer-optimization). |
| `head` | Offloads the output layer only. |

### Keep complete blocks on the GPU

In `resident` mode the Radeon computes attention, routing, shared experts and selected experts for each block assigned to it. The scheduler keeps the blocks together so the CPU passes the hidden state to the GPU once before logits return. The launcher adds two to the active block count for llama.cpp’s `-ngl`, which includes the output and the unused prediction block.

For the standard `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` filename, the CPU runs blocks 0–29 and the GPU runs blocks 30–39. Other filenames default to six GPU blocks. Use `RESIDENT_BLOCKS` to override the count. The measured ten-block IQ2 configuration uses 3,226 MiB of GPU model weights. Use `FA=off` to match the attention setting supported by this Radeon.

For a single conversation, use `-np 1`. For two independent requests, use `-np 2` to let llama.cpp batch their work. Consecutive blocks of a single token depend on one another. More slots can increase aggregate throughput but do not remove that dependency.

```sh
MODE=resident FA=off bench/mtp/serve.sh -np 2 --poll 10
```

### Parallel CPU workers

For one IQ2 conversation, the [optional CPU plugin](llm/fast/workers.patch) divides each eligible expert projection into 64 tasks. The existing llama.cpp threads each take an initial task, then claim more rows as they finish. Each task reads one selected expert and writes a distinct range of output rows. This avoids scanning 256 experts per worker. Prompt batches and unsupported tensor shapes use the original implementation.

The plugin uses the same Ninja build directory as the [stream scheduler](#telluda-transfer-optimization). With `QWEN_MODEL` set to the first IQ2 shard, build and run it from the repository root.

```sh
python3 llm/fast/build.py --workers
MODE=workers T=6 FA=off bench/mtp/serve.sh -np 1 --poll 10
```

Here `T=6` sets the CPU worker count and `-np 1` selects a single server slot. The worker pool divides one projection across CPU cores. The GPU executes the last ten blocks after receiving the CPU result. The original CPU plugin remains available through `MODE=resident`. See the [worker and concurrency measurements](bench/RESULTS.md#parallel-cpu-workers).

To test CPU weight repacking, substitute `MODE=repacked` in the launch command. On this Mac the loader repacked 378 MiB of Q4_K tensors. The two short IQ2 runs averaged 8.71 tokens/s, close to the earlier 8.72 tokens/s with `MODE=workers`. The [comparison](bench/RESULTS.md#cpu-weight-repacking) includes CPU speed limits and an estimate of active weights per token.

### Run routed experts on the GPU

```sh
MODE=experts bench/mtp/serve.sh -np 1 --poll 0
```

The launcher reserves up to 896 MiB of the 3,500 MiB device heap for expert weights. With `--cpu-moe`, system memory holds the backing tensors. The GPU selects experts, the CPU reads their IDs and uploads missing weights, and the GPU evaluates both hits and misses because `--moe-cache-cpu-share` is zero. Eight-token microbatches require at most 64 distinct selections per block.

In the [IQ3 cache experiment](bench/RESULTS.md#gpu-expert-cache), both responses matched the CPU reference at 2.03 and 1.99 tokens/s. The cache hit rate was 40.93%. The server uploaded 26,818 MiB of expert weights across warm-up and two requests. Initial prompt processing took 143 seconds with cold shader compilation.

```sh
python3 bench/mtp/check.py bench/checked/new-experts --modes cpu experts --poll 0 --repeats 2
```

## Qwen4 inference workflow

The IQ2 quick start keeps the first 30 blocks on the CPU and the last ten on the GPU. The CPU workers share the selected expert projections within each eligible block. The GPU receives the hidden state after block 29 and computes the remaining blocks and output layer.

```mermaid
flowchart LR
    A[Token input] --> B["CPU blocks 0–29<br/>6 workers share 64 tasks per eligible projection"]
    B -->|Hidden state| C["Radeon blocks 30–39<br/>3,226 MiB including output weights"]
    C --> D[Output logits] --> E[Select next token]
    E --> A
```

### IQ3 stream mode

The following diagrams show `MODE=stream` with IQ3. In [GPU expert mode](#run-routed-experts-on-the-gpu), expert IDs and missing weights cross the device boundary in place of the CPU expert inputs and outputs.

![Telluda stream mode for Qwen4. In each of 40 blocks, the Radeon GPU sends one activation to the Intel CPU, which routes it to 8 of 256 experts and returns their results to the GPU.](assets/telluda-qwen4-workflow.png)

In `MODE=stream`, llama.cpp loads the Qwen4 GGUF weights and the `ggml-cuda` plug-in. Telluda translates the plug-in’s PTX kernels into Metal shaders for the Radeon Pro 5500M. The Intel CPU runs the router and the selected experts.

<details>
<summary>View the benchmark sequence and correctness checks</summary>

```mermaid
sequenceDiagram
    participant Bench as Benchmark
    participant Server as llama-server
    participant GPU as Radeon via Telluda
    participant CPU as Intel CPU

    Bench->>Server: Warm up with 4 tokens
    Bench->>GPU: Run SSM kernel check
    Bench->>Server: Request 32 tokens with greedy decoding
    Note over Server,CPU: Process the prompt and select the first token
    loop 31 decode steps
        Server->>GPU: Start next token from the current state
        loop 40 transformer blocks
            GPU->>GPU: Compute attention and prepare expert input
            GPU->>CPU: Read the activation once
            CPU->>CPU: Route to 8 of 256 experts
            CPU->>CPU: Evaluate the selected experts
            CPU->>GPU: Upload routed expert results
            GPU->>GPU: Combine with shared expert and residual
        end
        GPU-->>Server: Return output logits
        Server->>Server: Select the highest-scoring token
    end
    Server-->>Bench: Return generated text and timings
    Bench->>GPU: Repeat SSM kernel check
    Bench->>Bench: Compare text with CPU reference
```

The benchmark measures generation speed over the 31 decode steps. The 40 transformer blocks exclude the optional multi-token prediction block, which is inactive in this workflow.

</details>

## How Telluda manages memory

In `MODE=stream`, the 26.76 GiB Qwen4 model runs on an 8 GB Radeon because the CPU evaluates the routed experts locally. **The expert weights stay on the CPU side.** Each block sends an activation to the CPU and returns the expert results to the GPU.

![Telluda memory management in stream mode. A 64 MiB shared staging buffer carries activations from the Radeon to the CPU and expert results back to the Radeon.](assets/telluda-memory-management.png)

### Where the memory goes

The [server launcher](bench/mtp/serve.sh) uses the following placement in `MODE=stream` with the default 4,096-token context.

| Location | Size | Contents and lifetime |
|---|---:|---|
| Disk | 26.76 GiB | Two memory-mapped GGUF files. macOS can reclaim clean file-backed pages and reload them on demand. |
| CPU · routed experts | 13.20 GiB | Quantized expert weights across 40 active blocks. The router selects 8 of 256 experts per block for each token. |
| CPU · embeddings | 10.73 GiB + 272.81 MiB | The per-layer embedding table and input token table. Each lookup accesses selected rows. |
| CPU · router | 80 MiB | Projection weights used to score the experts. |
| Shared Metal buffer | 64 MiB | Temporary host-visible space reused for uploads and readbacks. |
| Private GPU heap | 3,500 MiB requested | Attention, shared-expert and output weights, GPU-side inference state and temporary computation buffers. |

The CPU figures sum the encoded tensor sizes in both GGUF files, excluding the optional prediction block (`blk.40.*`). The files already contain those tensors, so adding the disk and CPU rows would double-count them. Actual RAM use varies with page residency, inference state and scratch space.

### What moves during one decode step

1. **GPU to CPU.** Each block produces 2,048 FP32 values for one token, or 8 KiB. Metal copies them into the staging buffer. Telluda waits for completion before the CPU reads the data.
2. **Reuse on the CPU.** The router and expert projections view the same activation with different shapes. The [scheduler](llm/fast/stream.patch) verifies that the two contiguous views share the same producer, buffer, address, type and length. It reads the GPU once and copies the result locally for the second input. Across 40 blocks this avoids **40 readbacks and 320 KiB per decode step**.
3. **Expert computation.** The selected weights represent `13,520 MiB × 8/256 = 422.5 MiB` per token across all blocks. This estimates the CPU-side weight data involved. Cache reuse and memory access patterns determine actual DRAM traffic.
4. **CPU to GPU.** Telluda stages the expert results and queues a Metal copy into the private heap. The GPU combines them with the shared expert and residual. The next token reuses the weights and updates the attention cache and recurrent state.

### Allocation and reuse

`TELLUDA_HEAP_MB` sets the requested heap size in MiB, subject to Metal’s maximum buffer length. Telluda reserves the first 64 KiB, rounds allocations up to 256 bytes and takes the first free range large enough. It merges adjacent ranges when buffers are freed. A request can fail if the free space is fragmented, even when the total free space exceeds the request.

`TELLUDA_STAGING_MB` controls a separate transfer buffer. Telluda splits large transfers into chunks and waits for outstanding copies before reusing the same space. Increasing this buffer does not increase the space available for GPU weights.

### Checking the transfer counts

Set `TELLUDA_STATS=1` when starting the server to print cumulative transfer statistics at exit. In the eight-thread [control](bench/checked/stream/control-8-0.log) and [stream](bench/checked/stream/stream-8-0.log) runs, GPU-to-CPU reads fell from **6,097 to 3,220** and volume fell from **426.5 to 380.5 MB**. These totals include startup, a four-token warm-up and two 32-token responses to a 25-token prompt. Peak memory usage requires a separate measurement. The [benchmark](bench/RESULTS.md#telluda-transfer-experiment) ran under a 20% CPU speed limit.

## Telluda transfer optimization

The [scheduler patch](llm/fast/stream.patch) targets the existing Intel Mac build of llama.cpp b59625c. The isolated build requires the original Ninja build directory and its object files.

```sh
python3 llm/fast/build.py
MODE=stream TELLUDA_DEVICE=amd bench/mtp/serve.sh -np 1 --poll 0
```

For a matched comparison, run the following command from the repository root with a fresh output path. Both modes use direct loads, CPU routing, and disabled weight repacking. The benchmark checks the final warm-up log entry for 40 reused transfers in `stream` mode and zero in `control` mode.

```sh
python3 bench/mtp/check.py bench/checked/new-stream --modes cpu control stream --poll 0 --repeats 2
```

See [the transfer measurements](bench/RESULTS.md#telluda-transfer-experiment) for generation rates and thermal limits.

## Build and dependencies

The test machine used macOS 14.4.1 and an eight-core Intel Core i9-9880H. The scripts assume [llama.cpp](https://github.com/ggml-org/llama.cpp) at `b59625c` under `~/src/llama.cpp`, and Telluda on branch `llm-ggml` under `~/ENV5/telluda`. Adjust the paths for other installations.

The test setup uses these external components.

- A release build of Telluda, the CUDA runtime, cuBLAS and GEMM shims under `telluda/cudart`, and the Clang 15 toolchain referenced by [objc.sh](llm/objc.sh). The [archived Telluda patch](llm/telluda_wip_1814.patch) captures part of the local runtime changes. It omits the shims and later direct-load optimization.
- NVIDIA CUDA 11.8 headers assembled under `llm/cuda-sdk/` from the runtime, compiler and related header packages. Keep the supplied `ptxas`, `fatbinary` and `telluda_compat.h` stand-ins. The repository excludes NVIDIA headers and model weights.
- CMake, Ninja, the macOS command-line developer tools and Python 3.

### Telluda and CPU build

Configure the host build with dynamic backends. The Telluda plug-in loads separately from llama.cpp’s native Metal backend.

```sh
src="$HOME/src/llama.cpp"
cmake -S "$src" -B "$src/build-host" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_BACKEND_DL=ON -DGGML_METAL=OFF -DGGML_CUDA=OFF
cmake --build "$src/build-host" --target llama-server llama-bench
```

Create `llm/obj` and `llm/ptx`. Compile each `ggml-cuda` source in the [source inventory](llm/files_all.txt) with `llm/objc.sh` using your local source paths. Link the objects, generate the convolution PTX and build the standalone checker.

```sh
LDEXTRA="-Wl,-ld_classic -Wl,-no_fixup_chains -Wl,-segprot,__NV_CUDA,rw,rw" llm/link.sh
llm/ptxc.sh "$src/ggml/src/ggml-cuda/ssm-conv.cu"
lib="$HOME/ENV5/telluda/target/release"
clang -O2 -Illm/cuda-sdk/include llm/kt/ssm.c -L"$lib" -ltelluda \
  -Wl,-rpath,"$lib" -o llm/kt/ssm
```

The test build used the classic Apple linker because the newer linker crashed on these objects. Disabling chained fixups preserved the fat-binary wrapper pointer.

### Optional Vulkan comparison

The separate [MoltenVK launcher](bench/vk/serve.sh) uses IQ3 and port 8098. Flash attention was disabled because it produced incorrect text on this GPU.

```sh
brew install molten-vk vulkan-headers vulkan-loader glslang shaderc
src="$HOME/src/llama.cpp"
cmake -S "$src" -B "$src/build-vk" -DGGML_METAL=OFF -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$src/build-vk" --target llama-server llama-bench
NCPUMOE=41 bench/vk/serve.sh
```

## Known issues

- A bridgeOS crash preceded a GPU fault that caused lost shared-memory stores and NaNs in the SSM check. A cold restart cleared the fault, which later recurred. An experimental 11.5 GB shared-buffer configuration preceded the crash. The cause remains unconfirmed. See the [incident record](bench/RESULTS.md).
- Earlier operation tests found a Metal nesting-limit failure for CUB `ARGSORT` above 1,024 columns and a timeout for `DSV4_HC_COMB`. Standalone validation of the full `MUL_MAT` and `MUL_MAT_ID` suites remains incomplete. See [operation tests](bench/ops/).

## Repository layout

| Path | Contents |
|---|---|
| `llm/ptxc.sh` | Compiles one `ggml-cuda` `.cu` file to PTX (sm_61) with Telluda's clang 15 |
| `llm/objc.sh` | Full host and device compile of one `.cu` file to an object, with PTX wrapped in a Telluda fat-binary container |
| `llm/link.sh` | Links the objects and Telluda's cudart, cuBLAS and GEMM shims into `build-host/bin/libggml-cuda.so` |
| `llm/cuda-sdk/bin/` | Stand-in `ptxas` (empty cubin) and `fatbinary` (container `TLDAFB01` + length + PTX) |
| `llm/cuda-sdk/include/telluda_compat.h` | Compatibility header for the CUDA 11.8 header set |
| `llm/census.py`, `llm/*.txt` | PTX instruction census and the build inventories used to plan the port |
| `llm/telluda_wip_1814.patch` | Archived Telluda PTX translation and profiling changes |
| `llm/kt/ssm.c` | Standalone driver-API repro of `ssm_conv_long_token_f32`, used to isolate the post-crash AMD shared-memory fault |
| `llm/fast/` | Isolated stream scheduler, CPU expert queue and comparison test |
| `bench/checked/` | Server logs, generated text and timing records |
| `bench/RESULTS.md` | Full results log |
| `bench/ops/` | `test-backend-ops` operation tests |
| `bench/mtp/` | `serve.sh` (Telluda or CPU llama-server), `ask.py` (fixed greedy request with timing), `check.py` (benchmark and validation), MTP drafting logs |
| `bench/vk/` | Vulkan launcher, expert-layer sweep, fair A/B scripts, logs and the CPU-limit trace |

## Acknowledgements

The Vulkan settings for the Radeon Pro 5500M follow a community guide by khalidhalba-jhu ([gist](https://gist.github.com/khalidhalba-jhu/d066c664e2b3386856d38464cf636692/)). llama.cpp is by the ggml-org contributors, and the model weights are by Qwen and Unsloth under their own licences.
