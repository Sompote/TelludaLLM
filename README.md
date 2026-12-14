# TelludaLLM

TelludaLLM runs the Qwen4-35B-A3B mixture-of-experts model (Unsloth `UD-IQ3_XXS` GGUF, 28.7 GB) on a 2019 Intel MacBook Pro by compiling llama.cpp's unmodified `ggml-cuda` backend to PTX and executing it on the Mac's AMD GPU through [Telluda](https://github.com/Sompote/Telluda), a CUDA-on-Metal runtime. The repository holds the build pipeline, a standalone kernel repro, and every benchmark log, and it also compares this path with mainline llama.cpp on Vulkan (MoltenVK) and with plain CPU inference. CPU-only inference is the fastest configuration measured so far (6.5 to 8.3 tok/s), but the late GPU comparisons were taken while the AMD GPU was in a faulty state and must be repeated (see the correction below).

## Correction (15 December 2026)

The GPU rows in the result table below are not valid. A later check showed that the AMD GPU had entered a faulty state at about 22:30 on 14 December, before those runs, in which it loses shared-memory stores and returns garbage text through both Telluda and Vulkan. The fault is the same one first seen after the bridgeOS crash, it came back without a crash, and it persists until the machine is restarted, so it belongs to the GPU or its driver and not to Telluda. Kernels also run about nine times slower in that state (a warm Q8_0 2048x2048 mat-vec takes 415 us against 48.8 us on the healthy GPU), and the outputs of those benchmark runs were not checked. The CPU-only figures stand. The valid healthy-GPU figures are Telluda 6.31 tok/s against CPU-only 7.21 tok/s with `llama-bench`, and 4.6 to 4.7 tok/s for Telluda and Vulkan on their first cold runs with correct output. The GPU comparison must be repeated after a restart, with `llm/kt/ssm` run before and after every benchmark. See the correction section of [`bench/RESULTS.md`](bench/RESULTS.md).

## Result (GPU rows superseded by the correction above)

The table below comes from a fair A/B protocol (`bench/vk/ab.sh`, `bench/vk/ab_telluda.sh`). Each run started at `CPU_Speed_Limit = 100`, used 8 threads and the same greedy prompt, and generated 32 tokens, with the modes alternating over three rounds. In both GPU modes the dense layers sit on the Radeon Pro 5500M and all 41 expert layers stay on the CPU.

| Setup | Generation, tok/s (3 rounds) | Mean | Prompt, tok/s | CPU limit at end of run |
|---|---|---:|---|---|
| CPU only | 6.77, 7.94, 7.97 / 8.98, 7.49, 8.27 | 7.6 / 8.3 | 21.5–28 | 89–100 % |
| Vulkan (MoltenVK), dense on GPU | 3.46, 3.12, 3.96 | 3.5 | 6.5–12 | 68–100 % |
| Telluda (CUDA on Metal), dense on GPU | 2.91, 2.90, 2.48 | 2.8 | 4.7–6.0 | 52–100 % |

Both GPU routes produce correct output. Telluda's greedy output is identical to the CPU, and Vulkan drifts by one word, which is normal floating-point divergence. Speed, however, is limited by two effects. Every token crosses between CPU and GPU twice in each of the 41 layers, because the 13.6 GiB of routed experts cannot fit in VRAM, and those transfers cost more than the GPU saves. In addition, the CPU and GPU share heat pipes and a 90 W adapter on a worn battery, so GPU load pulls the macOS CPU speed limit down to 20 % within about 90 s, whereas a CPU-only load settles near 47 %.

A memory-bandwidth estimate explains the ceiling. Each token reads about 2.4 GB of dense weights (attention, shared expert, output head) and about 0.43 GB of routed experts (8 of 256), so at the CPU's roughly 30–40 GB/s the CPU-only limit is about 10–13 tok/s even at full clock. A target of 20 tok/s therefore needs either a model that fits entirely in the GPU's 8 GB or a larger discrete GPU. Full details, including the earlier Telluda speed-up rounds and the throttling measurements, are in [`bench/RESULTS.md`](bench/RESULTS.md).

## Hardware and software

The test machine is a MacBook Pro 16-inch (2019) with an Intel Core i9-9880H (8 cores), 32 GB of RAM, an AMD Radeon Pro 5500M with 8 GB, and an Intel UHD 630, running macOS 14.4.1. The model is Qwen4-35B-A3B `UD-IQ3_XXS` from Unsloth (architecture `qwen4exp`, 41 blocks, 256 experts, 8 active). llama.cpp is at commit `b59625c`, built twice: `build-host` with `GGML_BACKEND_DL` for the Telluda plug-in and CPU runs, and `build-vk` with `GGML_VULKAN=ON` and `GGML_METAL=OFF`.

## Repository layout

| Path | Contents |
|---|---|
| `llm/ptxc.sh` | Compiles one `ggml-cuda` `.cu` file to PTX (sm_61) with Telluda's clang 15 |
| `llm/objc.sh` | Full host and device compile of one `.cu` file to an object, with PTX wrapped in a Telluda fat-binary container |
| `llm/link.sh` | Links the objects and Telluda's cudart, cuBLAS and GEMM shims into `build-host/bin/libggml-cuda.so` |
| `llm/cuda-sdk/bin/` | Stand-in `ptxas` (empty cubin) and `fatbinary` (container `TLDAFB01` + length + PTX) |
| `llm/cuda-sdk/include/telluda_compat.h` | Compatibility header for the CUDA 11.8 header set |
| `llm/census.py`, `llm/*.txt` | PTX instruction census and the build inventories used to plan the port |
| `llm/telluda_wip_1814.patch` | Telluda changes on branch `llm-ggml` (PTX translation fixes, cudart/cuBLAS shims, profiling hooks) |
| `llm/kt/ssm.c` | Standalone driver-API repro of `ssm_conv_long_token_f32`, used to isolate the post-crash AMD shared-memory fault |
| `bench/RESULTS.md` | Full results log |
| `bench/ops/` | `test-backend-ops` results for every op on Qwen's path |
| `bench/mtp/` | `serve.sh` (Telluda or CPU llama-server), `ask.py` (fixed greedy request with timing), MTP drafting logs |
| `bench/vk/` | Vulkan launcher, expert-layer sweep, fair A/B scripts, logs and the CPU-limit trace |

## Reproducing

The scripts use absolute paths (`~/src/llama.cpp`, `~/ENV5/telluda`, `~/models/qwen4-35b`), so edit them for another machine. The NVIDIA CUDA 11.8 headers are not redistributed here. Assemble a header-only CUDA root from NVIDIA's pip wheels (`nvidia-cuda-runtime-cu11`, `nvidia-cuda-nvcc-cu11` and the related header packages) under `llm/cuda-sdk/`, keeping the stand-in `bin/` tools and `telluda_compat.h` from this repository.

**Telluda path.** Build Telluda from branch `llm-ggml` with the patch applied, configure llama.cpp as `build-host` with `-DGGML_BACKEND_DL=ON`, compile every `ggml-cuda` source with `llm/objc.sh`, and link with

```sh
LDEXTRA="-Wl,-ld_classic -Wl,-no_fixup_chains -Wl,-segprot,__NV_CUDA,rw,rw" llm/link.sh
```

The new Apple linker segfaults on these objects, and chained fixups leave the fat-binary wrapper pointer unrebased, which is why these flags are required. Then run

```sh
bench/mtp/serve.sh            # Telluda: TELLUDA_HEAP_MB=3500 TELLUDA_ROUTE=gpu, -dev CUDA0 -ngl 99 --n-cpu-moe 99 --no-op-offload
python3 bench/mtp/ask.py 8099 128
```

**Vulkan path.** Install the Vulkan tools with `brew install molten-vk vulkan-headers vulkan-loader glslang shaderc` (Homebrew builds several of them from source on macOS 14 Intel, which takes about 45 minutes), then build and run

```sh
cmake -B build-vk -DGGML_METAL=OFF -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-vk -j -t llama-server llama-bench
NCPUMOE=41 bench/vk/serve.sh   # GGML_VK_VISIBLE_DEVICES=0 (AMD), -fa off, -c 4096
```

Flash attention must stay off on RDNA through MoltenVK, otherwise the output turns to gibberish, and the Metal backend of llama.cpp fails on this GPU.

**CPU only**, which is the fastest option here, runs with `MODE=cpu bench/mtp/serve.sh`.

Check `pmset -g therm` before timing anything. Results are only valid while `CPU_Speed_Limit` is 100, and on this laptop it drops within one or two minutes of sustained load.

## Known issues

After a bridgeOS (T2) crash, the AMD GPU lost about 40 % of its shared-memory stores and produced NaN output, which `llm/kt/ssm.c` reproduces, and a cold restart cleared the fault. A Telluda pool layout of about 11.5 GB of shared Metal buffers (`TELLUDA_POOLS=vram:3300,sys:3350,...`) preceded that crash, so do not rerun it blindly. Off Qwen's path, CUB `ARGSORT` above 1024 columns exceeds Metal's bracket-nesting limit and `DSV4_HC_COMB` times out on the GPU, and the `MUL_MAT` and `MUL_MAT_ID` suites have only been exercised through end-to-end runs. Telluda measured 6.3 tok/s with `llama-bench` on an earlier evening, a figure that the server-based A/B protocol above does not reproduce, and the gap has not been investigated.

## Acknowledgements

The Vulkan settings for the Radeon Pro 5500M follow a community guide by khalidhalba-jhu ([gist](https://gist.github.com/khalidhalba-jhu/d066c664e2b3386856d38464cf636692/)). llama.cpp is by the ggml-org contributors, and the model weights are by Qwen and Unsloth under their own licences.
