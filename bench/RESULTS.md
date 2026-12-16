# Qwen4-35B-A3B (UD-IQ3_XXS) on the 2019 MacBook Pro: Telluda CUDA path vs CPU (14 Dec 2026)

Machine: i9-9880H 8 cores, 32 GB RAM, Radeon Pro 5500M 8 GB, macOS 14.4.1. llama.cpp b59625c, host build with
GGML_BACKEND_DL; ggml-cuda compiled by clang 15 to PTX (sm_61) and run through Telluda (branch llm-ggml) as
libggml-cuda.so. Runs at nice 10, 6 threads, same session, Tigriden app and other load present.

## Correctness
- Greedy (temp 0, top-k 1), 48 tokens, prompt "Explain soil consolidation in three sentences.":
  Telluda output IDENTICAL to CPU-only output (run_cpu.txt vs run_telluda2.txt).
- test-backend-ops vs CPU, every op on Qwen's path passes (ops/summary*.txt): ADD 182, GET_ROWS 244, RMS_NORM 123,
  MUL 151, SCALE 13, CPY 288, CONT 93, SOFT_MAX 243, ROPE 716, SUM_ROWS 17, CONCAT 255, TOP_K 536, SSM_CONV 77,
  GATED_DELTA_NET 96, L2_NORM 23, DSV4_HC_PRE 22, DSV4_HC_POST 31, LIGHTNING_INDEXER 294, SET_ROWS 214, CLAMP 10,
  FILL 12, CONV_2D_DW 17, SILU 30, SIGMOID 31, SWIGLU 38, SQRT 11, ABS 30, SGN 30. 0 numeric failures.
- Not yet tested: MUL_MAT / MUL_MAT_ID suites (only exercised through the end-to-end run), FLASH_ATTN_EXT suite.
- Known failures off Qwen's path: ARGSORT > 1024 columns (CUB onesweep kernel: Metal "bracket nesting > 256"),
  DSV4_HC_COMB (GPU timeout).

## Speed (llama-bench, -p 64 -n 32 -r 2, -fa 1)
| config | pp64 tok/s | tg32 tok/s |
|---|---:|---:|
| Telluda GPU: -ngl 99 --n-cpu-moe 99, n-gram table on CPU | 4.69 ± 0.56 | 2.33 ± 0.24 |
| CPU only (-dev none) | 6.21 ± 1.01 | 2.70 ± 0.20 |

Telluda is about 14 % slower than CPU-only for generation and 25 % slower for prompt reading in this
configuration. Both are far below the plan's 8-13 tok/s estimate; the 26.75 GiB of weights in 32 GB RAM
with other apps running suggests paging, not checked yet.

## Speed-up round (14 Dec 2026, afternoon)
Measured with new TELLUDA_STATS phase timers (rt.rs `prof`), GPU timestamps and test-backend-ops perf mode.
Diagnosis per generated token (before): 225 ms, of which GPU busy 97 ms, sync waits 130 ms (~285 syncs),
81 device-to-host reads 32 ms, 26 device-to-device copies through the host 42 ms; launch host cost 10 ms.
Kernels themselves are fine on large matrices (mat-vec 4096x14336: f32 164 GB/s, Q8_0 101 GB/s, Q6_K 70 GB/s).

Fixes in Telluda (branch llm-ggml):
1. narrow (8/16-bit) loads read the aligned uint word once instead of byte by byte (TELLUDA_NARROW_BYTES=1 = old way)
2. dp4a as a char4 vector multiply on Metal
3. device-to-device copies as a GPU blit when both sides are GPU-resident (1380 ms -> 29 ms)
4. cudaStreamSynchronize / cudaEventSynchronize submit queued work instead of waiting (TELLUDA_STRICT_SYNC=1 = old way);
   device-to-host copies still wait, so results are unchanged (greedy output identical to CPU)
5. barrier translation: __syncthreads fences device memory too; __syncwarp -> simdgroup_barrier;
   __syncthreads_and/or/count implemented (were silently plain barriers)
Run with --no-op-offload (-nopo 1): otherwise llama.cpp copies the CPU expert weights to the GPU for every
prompt batch >= 32 tokens (16.6 GB of uploads in one benchmark).

Three interleaved pairs, -p 64 -n 64 (final_pairs.txt), machine load 4-20:
| | pp64 tok/s (3 runs) | mean | tg64 tok/s (3 runs) | mean |
|---|---|---:|---|---:|
| Telluda GPU | 9.94, 10.50, 12.10 | 10.8 | 4.08, 2.83, 3.94 | 3.62 |
| CPU only | 9.87, 7.02, 8.38 | 8.4 | 2.68, 2.80, 2.70 | 2.73 |
Telluda is now faster than CPU-only: generation +33 %, prompt +29 % (means of 3 interleaved runs; single runs vary up to 2x with load).

Open: FLASH_ATTN_EXT hs=256 small-batch cases sit near the 5e-4 NMSE threshold (pass or fail with the random inputs);
likely CPU reference rounds Q to f16 while the sm_61 tile path keeps f32 - not verified on real Pascal hardware.
Remaining headroom: GPU is idle while the CPU runs experts and small mat-vecs reach only 20-30 GB/s.

## Push toward 10 tok/s (14 Dec 2026, evening) - not reached
Fair comparison, same settings (8 threads, no nice, quiet moment): Telluda 6.31 tok/s vs CPU-only 7.21 tok/s
(t=6: 6.00 vs 6.00; t=4: 4.45 vs 4.29). The earlier "+33 %" held only at nice 10 / 6 threads, where CPU-only
suffered more from the other apps. At full threads Telluda is NOT faster than CPU-only.

New tools: TELLUDA_KPROF=1 (per-kernel GPU time from Metal dispatch-boundary timestamps inside the real pipeline),
local Qwen-shaped mat-vec perf cases in test-backend-ops (needs TELLUDA_STRICT_SYNC=1 for valid timings).
Findings:
- Warm, back to back, Qwen mat-vec shapes run at 80-100 GB/s (Q8_0 2048x2048: 48.8 us). Inside the pipeline the
  same calls average ~39 GB/s: the GPU idles ~2-3 ms per layer while the CPU runs the experts and drops its clocks.
- TELLUDA_KEEPALIVE=20000 (spin kernel on a second queue) cut GPU kernel time 56 % (88 -> 39 ms/token; Q8_0 68 -> 27 us,
  Q6_K 1025 -> 498 us) but costs a CPU core; TELLUDA_KEEPALIVE=2000000 blocks the GPU (0.15-0.19 tok/s). Left off.
- Staging mode (default with TELLUDA_ROUTE=gpu; TELLUDA_STAGING=0 = old full mirror): no 3.5 GB host mirror,
  64 MB ring instead; peak footprint 0.91 GB; greedy output identical; Telluda GPU test passes in both modes.
- Bottleneck is now the CPU side (experts + ggml + 41 round trips): ~100-140 ms/token, very sensitive to machine
  load. During this session load average 8-25 (WindowServer ~60 %, Tigriden ~40 %, Safari/WebKit ~50 %) and
  5.6 GB of 7 GB swap in use; CPU-only alone swung 7.2 -> 2.9 tok/s within minutes.

## Vulkan/MoltenVK build (14 Dec 2026, 21:30-22:05)
After a cold restart the AMD shared-memory fault is gone (llm/kt/ssm exact on AMD and Intel) and Telluda greedy output equals CPU again.
Mainline llama.cpp built with GGML_VULKAN=ON over MoltenVK (~/src/llama.cpp/build-vk, run vk/serve.sh, -fa off, -c 4096,
dense on Vulkan0 = Radeon Pro 5500M, all 41 expert layers on CPU): output coherent (one-word drift from CPU at char 92),
tg 4.66 tok/s falling to 2.3 and then 0.44 tok/s. Cause: CPU_Speed_Limit 20, CPU_Scheduler_Limit 40-47, which stays after 10 min idle
with the battery at 31 C, on a 90 W adapter (the 16-inch model ships with 96 W) and a battery at 961 cycles marked "Service Recommended".
These numbers are therefore invalid; the expert-layer sweep waits for CPU_Speed_Limit = 100.

## Sustained-load test (14 Dec 2026, 22:25-22:40), CPU limit logged every 5 s
- Vulkan, dense on 5500M, T=8: ncpumoe 41 -> tg 3.69, 2.35; ncpumoe 33 -> 2.12, 1.09 tok/s (limit 50 -> 20 during the runs).
- Vulkan, T=4, ncpumoe 41: tg 2.29, 0.62 tok/s; limit 100 -> 20 in ~90 s and stays at 20 (vk/therm_t4.txt).
- Plain CPU load, 4 x `yes`, GPU idle: limit 100 -> 47 in ~60 s, steady at 47.
So the CPU alone settles at ~47 % clock, and GPU + CPU together push it to 20 %. The laptop (shared heat pipes, 90 W adapter,
worn battery) cannot sustain the load this split needs; 20 tok/s with the 35B-A3B on this machine is not reachable.

## Fair A/B, Vulkan vs CPU-only (14 Dec 2026, ~22:50; vk/ab.sh, vk/ab.txt)
Same build-vk binary, 8 threads, 32 tokens, each run started at CPU_Speed_Limit 100, three alternating rounds:
| | tg tok/s (3 rounds) | mean | pp tok/s | CPU limit at end |
|---|---|---:|---|---|
| Vulkan, dense on 5500M, experts on CPU | 3.46, 3.12, 3.96 | 3.51 | 6.5-12.1 | 100, 68, 70 |
| CPU only (-dev none) | 6.77, 7.94, 7.97 | 7.56 | 21.5-21.9 | 100, 97, 97 |
CPU-only is 2.2x faster at generation and ~2.5x at prompt. With the experts on the CPU every layer crosses PCIe/MoltenVK twice
(41 layers), and the GPU heat pulls the CPU limit to ~70 even in a 32-token run. Vulkan offload does not pay for this MoE here.

## Fair A/B, Telluda vs CPU-only (14 Dec 2026, ~23:05; vk/ab_telluda.sh, vk/ab_telluda.txt)
Same build-host binary, TELLUDA_ROUTE=gpu TELLUDA_DEVICE=amd, dense on CUDA0 (Telluda on 5500M), experts on CPU, 8 threads, 32 tokens, cool start:
| | tg tok/s (3 rounds) | mean | pp tok/s | CPU limit at end |
|---|---|---:|---|---|
| Telluda (AMD) | 2.91, 2.90, 2.48 | 2.76 | 4.7-6.0 | 100, 64, 52 |
| CPU only | 8.98, 7.49, 8.27 | 8.25 | 23-28 | 100, 89, 89 |
Ranking on this MoE: CPU-only 7.6-8.3 > Vulkan 3.5 > Telluda 2.8 tok/s. Yesterday's 6.31 (llama-bench, evening) is not reproduced
under this protocol (server, 32-token greedy, AMD forced); not re-investigated.

## Whole-layer split instead of experts-on-CPU (14 Dec 2026, ~23:40; split/run.sh, split/results.txt)
Earlier GPU runs kept attention (KQV + KV cache) on the GPU and moved only the routed experts to the CPU (--n-cpu-moe 41),
which costs 82 CPU<->GPU crossings per token. Telluda's 357 ms/token vs CPU 125 ms/token means ~2.8 ms per crossing.
Here the last NGL layers run entirely on the GPU (attention + experts) and the rest entirely on the CPU: 2 crossings per token.
llama-bench, 8 threads, -p 16 -n 32 -r 1, -fa 0, cool start each:
| Setup | GPU layers | pp16 tok/s | tg32 tok/s | CPU limit at end |
|---|---:|---:|---:|---|
| CPU only (Vulkan build, ngl 0) | 0 | 10.4 | 6.54 | 100 |
| Vulkan whole layers | 6 | 15.5 | 5.82 | 64 |
| Vulkan whole layers | 10 | 12.8 | 5.57 | 60 |
| Vulkan whole layers | 14 | 13.7 | 5.71 | 66 |
| Telluda whole layers | 6 | 14.7 | 4.27 | 68 |
| (before) Telluda, experts on CPU | 41 attn | 4.7-6.0 | 2.76 | 52-100 |
| (before) Vulkan, experts on CPU | 41 attn | 6.5-12 | 3.51 | 68-100 |
Whole-layer split lifts Telluda by ~55 % (2.76 -> 4.27) and Vulkan by ~63 % (3.51 -> 5.7), and prompt processing beats CPU,
but generation still trails CPU-only: the GPU heat pulls the CPU limit to 60-68 % and the CPU still runs 27-35 of 41 layers.
Telluda cannot go past ~6-7 layers: TELLUDA_HEAP_MB is clamped to Metal max_buffer_length (~3.5 GB) and ggml-cuda asks for
the GPU weights as one buffer (cudaMalloc 3.6 GB fails at ngl 10). Fix would be get_max_size in ggml-cuda (chunked weight
buffers) + a second VRAM pool. Greedy correctness of the split runs not re-checked (llama-bench only).

## CORRECTION (15 Dec 2026, 00:15): the AMD GPU was in its faulty state from about 22:30 on 14 Dec
The fault first seen after the 17:52 crash came back without a crash. Evidence:
- llm/kt/ssm on AMD at 00:01-00:10: 27,000-33,000 of 65,536 values wrong plus ~800 NaN, in both narrow-load modes, GPU at 62-69 C,
  still wrong after 10 min of cooling; Intel UHD exact. Same signature as after the crash.
- Saved greedy outputs: mtp/out_gpu_cold.txt (20:47, Telluda) and vk/out41.txt (21:46, Vulkan) are correct;
  vk/out_33.txt (22:31) and vk/out_41.txt (22:37) are "!!!!" garbage; Vulkan at 00:12 is garbage too (t15/out_vk_check.txt).
  The fault therefore sits in the GPU or its driver, not in Telluda, and it started between 21:46 and 22:31
  (first garbage file: the Vulkan sweep run with 8 expert layers on the GPU, CPU limit 20-50 at the time).
Consequences: every GPU speed in the sections "Sustained-load test", "Fair A/B, Vulkan vs CPU-only", "Fair A/B, Telluda vs
CPU-only" and "Whole-layer split" was measured while the GPU computed garbage, and outputs were not checked in those runs.
Those GPU numbers (Vulkan 3.5, Telluda 2.8, split 4.3-5.8 tok/s) are NOT valid. The CPU-only numbers (6.5-8.3 tok/s) stand.
Valid healthy-GPU numbers remain: Telluda 6.31 vs CPU 7.21 tok/s (14 Dec evening, llama-bench), Telluda 4.60 and Vulkan 4.66
tok/s on first cold runs after the 20:44 restart (both with correct output).
The faulty state is also slow: warm Q8_0 2048x2048 mat-vec 415 us (healthy, 14 Dec afternoon: 48.8 us); f32 4096x14336 9-13 ms
(healthy: 1.4 ms). GPU clock (1,454 MHz), power (32 W) and VRAM (5.7 GB free) look normal in this state (t15/gpumon.sh).

## Telluda work of this session (t15/), all measured in the faulty state, to be re-measured after a restart
- Profile (TELLUDA_KPROF): 270-290 ms/token in GPU kernels, 50 % in mul_mat_vec_q Q6_K (30 x attn_qkv_gate 19.7 MiB + output
  head 398 MiB), 38 % in Q8_0. Dense weights read per token: Q6_K 988 MiB + Q8_0 1,010 MiB. Launch overhead 14 us.
- msl.rs: the 48-bit pool mask on every device access is now emitted only when TELLUDA_POOLS is set (+8 %).
- msl.rs: TELLUDA_NARROW_DIRECT=1 (opt-in) loads 8/16-bit values through typed pointers instead of the aligned-word form:
  Q8_0 kernel 414 -> 222 us, Q6_K 494 -> 345 us, whole model 2.95 -> 3.41 tok/s. Correctness NOT verified (GPU faulty).
- Hand-edited shader bisect of the Q8_0 kernel (t15/mslv_*): barriers 0 %, warp shuffles ~5 %, dp4a ~20 %, loop 85 %.
- TELLUDA_KEEPALIVE no longer changes kernel time in this state. Telluda cannot hold more than ~6 whole layers
  (heap clamped to Metal max buffer length ~3.5 GB, ggml-cuda allocates the weights as one buffer).

## Telluda after restart, 15 December 2026

The fastest observed single-stream decode took 132.11 ms per step (7.57 tokens/s). The 20 tokens/s target requires 50 ms per step. That run passed both GPU checks and generated coherent text, but diverged from the CPU reference after “The user is”. The measurements below do not establish a speedup. CPU limits varied across runs and each GPU configuration has only one observation at each polling level.

The test used the same two IQ3_XXS shards, llama.cpp b59625c, eight threads, one slot, 4096 context, the 25-token prompt in [ask.py](mtp/ask.py), greedy sampling, and prompt caching disabled. A four-token warm-up preceded measurement. The server's generation rate counts 31 decode steps for 32 output tokens because prompt processing produces the first token. Each timed Telluda request passed the AMD SSM test immediately before and after generation with zero NaNs and zero errors above 1e-4 in 65,536 values. The exact-match column compares the entire response against the first CPU response with the same requested flash attention (FA) flag. The server logged an FA fallback for the GPU attention path with FA requested.

| Run directory | Configuration | FA requested | Poll | CPU limit (%) | Decode tokens/s | CPU text match |
|---|---|---|---:|---|---:|---|
| [base](checked/base/results.jsonl) | CPU | on | 50 | 100→100, 100→100 | 4.73, 7.19 | reference, yes |
| base | Telluda dense | on | 50 | 100→87 | 7.57 | no |
| [off](checked/off/results.jsonl) | CPU | off | 50 | 100→89, 100→85 | 6.07, 6.89 | reference, yes |
| off | Telluda direct loads | off | 50 | 100→83 | 6.49 | no |
| [lowpoll](checked/lowpoll/results.jsonl) | Telluda direct loads with CPU router | on | 0 | 45→39 | 4.40 | yes |
| lowpoll | Telluda direct loads | on | 0 | 35→31 | 4.07 | no |
| lowpoll | Telluda output layer only | on | 0 | 31→29 | 3.57 | yes |
| [retest](checked/retest/results.jsonl) | Telluda direct loads with CPU router | on | 1 | 41→35 | 4.62 | yes |

The CPU references themselves differed by one word with the FA flag changed. Direct loads with FA off matched the FA-on CPU text. With FA on, the standard Telluda and direct-load runs produced identical text. A single greedy comparison cannot determine the source of these differences or establish model-wide numerical accuracy.

The [direct](checked/lowpoll/direct-8-0.log) and [CPU router](checked/lowpoll/router-8-0.log) modes each made 3,275 device-to-host reads across initialization, warm-up and the measured request. The [output-only](checked/lowpoll/head-8-0.log) configuration reduced this to 37 while leaving the transformer blocks on the CPU. Earlier, an [output-only attempt](checked/placement/head-8-50.log) ended before timing because the CPU limit stayed below 100 for 120 seconds. Subsequent runs record the actual limit after a bounded wait.

To repeat the router retest against the saved reference, run from the repository root with a new output directory.

```sh
python3 bench/mtp/check.py bench/checked/repeat --modes router --poll 1 --cooldown 90 --fa on --reference bench/checked/base/cpu-8-50-0.txt
```

## Telluda transfer experiment

Qwen4 uses 40 transformer blocks during ordinary decoding. Block 40 is the optional multi-token prediction block. With the router on the CPU, ggml requested two CPU copies of the same contiguous GPU activation in each ordinary block. The [scheduler change](../llm/fast/stream.patch) checks the backend, buffer, data address, type, layout and length before reusing one read for both inputs. It queues the transfer on the producing stream before synchronization. Telluda stages host writes immediately, so the GPU can execute those writes in the same command buffer as their consumers.

An experimental CPU kernel assigned each routed expert to one thread through gate, up, SwiGLU and down projections. The [verification run](checked/fusiontest/verify-8-0.log) compared fused outputs byte for byte against the regular operations. The first [timing comparison](checked/ab/results.jsonl) showed a slowdown from 1.91 to 1.67 tokens/s with expert fusion and duplicate read elimination. Mean CPU split computation rose from 209 to 269 ms per decode step. The delivered stream mode uses the original CPU kernels.

The final comparison used a single server slot, direct loads on the Radeon, CPU routing, no repacking, polling disabled, and the same 25-token prompt, 4-token warm-up and 32-token greedy response as above. Timings exclude prefill and use 31 decode steps per response. I ran two consecutive requests per server, stream first at eight threads and control first at four. The [CPU reference](checked/base/cpu-8-50-0.txt) was fixed across configurations. All results are diagnostic because macOS limited the CPU to 20% at measurement boundaries. Load varied during the tests.

| Threads | Mode | Generation, tokens/s | Mean | Device-to-host reads per server |
|---:|---|---|---:|---:|
| 8 | [Control](checked/stream/control-8-0.log) | 1.91, 1.89 | 1.90 | 6,097 |
| 8 | [Stream](checked/stream/stream-8-0.log) | 2.19, 1.75 | 1.97 | 3,220 |
| 4 | [Control](checked/four/control-4-0.log) | 2.14, 1.31 | 1.72 | 6,097 |
| 4 | [Stream](checked/four/stream-4-0.log) | 2.23, 1.70 | 1.97 | 3,220 |

Means use unrounded rates from server timings. All eight responses matched the reference byte for byte, and all 16 SSM checks passed. The stream scheduler reused 40 transfers per decode step. The per-server counts include startup, warm-up and both timed requests. Total reads fell by 47.2%, with read volume falling from 426.5 to 380.5 MB. Much of the time spent waiting for reads includes the preceding GPU computation, so reducing the number of reads has a smaller effect on latency.

Mean generation increased by 3.4% with eight threads and 14.1% with four. Two observations per configuration under varying load give limited evidence about the size or repeatability of either speed change. The fastest stream response took 449 ms per decode step, including about 220 ms in CPU graph execution and 158 ms waiting for inputs to CPU graph segments. The target is 50 ms per step. Full-speed performance remains unmeasured for the new scheduler.

The eight-thread experiment used an isolated launcher with the experimental CPU fusion disabled. The four-thread experiment used the delivered scheduler library with the existing server and CPU plug-in. To reproduce the latter after running `python3 llm/fast/build.py`, use

```sh
python3 bench/mtp/check.py bench/checked/repeat-four --modes control stream --threads 4 --repeats 2 --poll 0 --cooldown 0 --fa on --reference bench/checked/base/cpu-8-50-0.txt
```

## GPU expert cache

On 15 December 2026, I tested llama.cpp’s MoE cache through Telluda on the Radeon Pro 5500M. The [initial trial](checked/experts/experts-8-0.log) used a 640 MiB cache budget and a 32-token microbatch limit. Two groups had only 95 slots each, fewer than the 168 slots needed to guarantee coverage of a 21-token prompt segment with eight experts per token. The [single response](checked/experts/results.jsonl) matched the CPU reference at 3.14 tokens/s with the CPU speed limit falling from 37% to 29%.

The delivered `MODE=experts` uses an 896 MiB budget and eight-token microbatches. The [server log](checked/experts896/experts-8-0.log) reports 893.60 MiB allocated across 40 blocks. The three groups had 406, 134 and 134 slots, each sufficient for the maximum of 64 selections in one block per microbatch. The CPU manages the cache and stages uploads. The GPU computes selected experts, including misses.

The test used eight threads, one slot, a 4,096-token context, polling disabled and the same 25-token prompt as the transfer experiment. Flash attention fell back to disabled. A four-token warm-up took 147 seconds including prompt processing and cold compilation. Each measured response used greedy decoding with 31 timed decode steps for 32 output tokens.

| Request | CPU speed limit | Prompt tokens/s | Decode tokens/s | CPU text match |
|---|---|---:|---:|---|
| [First](checked/experts896/experts-8-0-0.txt) | 25% → 20% | 3.69 | 2.03 | Yes |
| [Second](checked/experts896/experts-8-0-1.txt) | 20% → 20% | 3.01 | 1.99 | Yes |

Both [responses and kernel checks](checked/experts896/results.jsonl) passed against the [CPU text](checked/base/cpu-8-50-0.txt) and the SSM tolerance. Across warm-up and both requests, the cache recorded 14,082 hits and 20,320 misses, with zero misses computed on the CPU. The 40.93% hit rate left 26,817.93 MiB of expert uploads. The differing CPU limits and small sample preclude a speedup claim.

```sh
python3 bench/mtp/check.py bench/checked/repeat-experts --modes experts --reference bench/checked/base/cpu-8-50-0.txt --poll 0 --cooldown 0 --repeats 2
```

## Two-bit versus three-bit Qwen4

The [Unsloth IQ2 release](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ2_XXS) and [IQ3 release](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ3_XXS) use mixed precision. Both have the same 11,520,258,240-byte embedding shard. The IQ2 first shard passed SHA-256 verification against the published LFS object ID `a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b`.

| Weight data | UD-IQ3_XXS | UD-IQ2_XXS |
|---|---:|---:|
| Both GGUF files, decimal GB | 28.74 | 23.40 |
| Routed experts in 40 active blocks, MiB | 13,520 | 8,880 |
| Selected expert weights per decode step, MiB | 422.5 | 277.5 |
| Dense weights, router and output, MiB | 2,149.92 | 1,698.79 |
| GPU model buffer with six complete blocks and output, MiB | 2,795.12 | 2,109.61 |

For each tensor in the first shard, multiply the element count by the encoded bytes per quantization block and divide by the elements per block. Exclude `blk.40.*` and `token_embd.weight`. Sum tensors containing `_exps.` separately and multiply that sum by 8/256 to estimate the active expert weights. Adding the remaining dense, router and output tensors gives 2,572.42 versus 1,976.29 MiB per step, a 23.2% reduction in logical weight data. Runtime memory traffic also depends on caching, dequantization and kernel access patterns.

For this test, `MODE=resident` sets `-ngl 8` because llama.cpp counts the output and the unused prediction block. The final six active blocks and output use GPU memory for the lifetime of the server. The first 34 blocks run on the CPU. Both quantizations produced two graph segments. The test used eight threads, one slot, polling at 10, flash attention disabled, a 4,096-token context, the same 25-token prompt, a four-token warm-up and 31 timed decode steps per 32-token greedy response. Each GPU response is compared with its own quantization’s CPU text. A mismatch stops further repeats of that mode.

| Test order | CPU tokens/s | Telluda tokens/s | CPU speed limit during Telluda | GPU text matched same-quantization CPU |
|---|---|---|---|---|
| [IQ3 during IQ2 download](checked/quant3/results.jsonl) | 1.74, 2.10 | 2.14 | 20% → 20% | No |
| [IQ2](checked/quant2/results.jsonl) | 3.81, 3.35 | 3.48, 3.52 | 22% → 22% both times | Yes, both |
| [IQ3 after download](checked/quant3-repeat/results.jsonl) | 1.83, 2.67 | 2.25 | 22% → 20% | No |

All GPU kernel checks passed. In both IQ3 tests, Telluda generated “one-dimensional theory” where the CPU generated “one-dimensional consolidation theory”. The two [IQ2 GPU responses](checked/quant2/resident-8-10.log) matched the [IQ2 CPU response](checked/quant2/cpu-8-10-0.txt) byte for byte. The IQ2 and IQ3 references themselves differed. One prompt cannot establish how quantization affects answer quality.

IQ2 was faster in these throttled tests. Its mean Telluda rate of 3.50 tokens/s was similar to its CPU mean of 3.58 tokens/s. The sample size, background load and changing CPU limits preclude an estimate of full-speed performance. Reproduce the test with the [launcher instructions](../README.md#reproduce-the-quantization-comparison) and `RESIDENT_BLOCKS=6`.

## Resident GPU blocks

With ten IQ2 blocks, the Radeon takes over at block 30. It computes the last ten blocks, including their routed experts, and the output layer. The CPU runs blocks 0–29. The [server log](checked/iq2-ten-repeat/resident-8-10.log) reports two graph segments, 3,225.71 MiB of GPU weights and 221 MiB free in the 3,500 MiB heap at shutdown. Block 29 alone would require about 262 MiB more for its weights.

The table follows execution order. Each server used eight threads, one slot, a 4,096-token context, polling at 10 and flash attention disabled. After a four-token warm-up, the benchmark timed 31 decode steps for each 32-token greedy response to the fixed 25-token prompt. All six responses matched the [IQ2 CPU reference](checked/quant2/cpu-8-10-0.txt) byte for byte. All 12 SSM checks passed.

| GPU blocks | GPU weight buffer | CPU limit at request boundaries | Decode tokens/s | Mean tokens/s |
|---|---:|---|---|---:|
| [10, initial](checked/iq2-ten/results.jsonl) | 3,225.71 MiB | 37% → 31%, 31% → 22% | 5.43, 3.47 | 4.45 |
| [6](checked/iq2-six/results.jsonl) | 2,109.61 MiB | 20% at both ends | 2.92, 2.76 | 2.84 |
| [10, repeat](checked/iq2-ten-repeat/results.jsonl) | 3,225.71 MiB | 20% at both ends | 3.43, 3.06 | 3.24 |

At the same reported CPU limit of 20%, the ten-block mean was 14.2% higher, calculated from unrounded rates. Two requests per placement with uncontrolled background load provide limited evidence about repeatability. The initial 5.43 tokens/s observation occurred at a higher CPU limit.

With `QWEN_MODEL` set to the first IQ2 shard, use a new directory for each run.

```sh
for blocks in 6 10; do
  RESIDENT_BLOCKS="$blocks" python3 bench/mtp/check.py "bench/checked/repeat-iq2-$blocks" \
    --modes resident --fa off --poll 10 --cooldown 0 --repeats 2 \
    --reference bench/checked/quant2/cpu-8-10-0.txt
done
```

## Parallel CPU workers

The [worker plugin](../llm/fast/workers.patch) uses llama.cpp’s existing CPU thread pool to distribute rows from eight selected experts through one atomic counter. Each projection has 64 tasks. Gate and up projections use 64 output rows per task, while down projections use 256. The projections have different inner dimensions, so both task sizes process 131,072 weights. Workers use the original quantized dot products. Each writes its own rows without a cross-worker sum.

The optimization applies to eligible single-token projections in the 30 CPU blocks. Multi-token inputs use llama.cpp’s original path. The ten GPU blocks and output layer are unchanged. The [benchmark](mtp/check.py) checks for the queue activation message, requested worker count, actual GPU placement, two graph segments, GPU kernel checks and byte equality against the IQ2 CPU reference.

The initial [six-worker](checked/iq2-workers6/results.jsonl) and [eight-worker](checked/iq2-workers/results.jsonl) tests ran under different CPU limits. With six workers, the queue produced 6.13 and 5.47 tokens/s at 37% → 35% and 35% → 31%. With eight, it produced 3.74 and 3.53 at 25% → 22% and 22% → 20%. The [standard six-thread scheduler](checked/iq2-threads6/results.jsonl) ran at 3.32 and 3.23 tokens/s under a lower CPU limit than the six-worker queue.

After the machine cooled, I compared the two schedulers at each worker count. Both used the same IQ2 weights, ten GPU blocks and one server slot. The six-thread run used no cooldown wait. The eight-thread run reversed the scheduler order and allowed up to 15 seconds for CPU recovery. Each row reports two responses of 31 timed decode steps each, with means calculated before rounding. All eight responses matched the CPU reference. All 16 GPU kernel checks passed.

| Test order | CPU workers | Mode | CPU speed limit | Decode tokens/s | Mean tokens/s |
|---|---:|---|---|---|---:|
| [1](checked/iq2-queue-ab/results.jsonl) | 6 | resident | 100% at all boundaries | 6.20, 8.63 | 7.42 |
| [2](checked/iq2-queue-ab/results.jsonl) | 6 | workers | 100% at all boundaries | 8.39, 9.05 | 8.72 |
| [3](checked/iq2-queue-ba8/results.jsonl) | 8 | workers | 100% at all boundaries | 8.07, 8.15 | 8.11 |
| [4](checked/iq2-queue-ba8/results.jsonl) | 8 | resident | 97% → 89%, 93% → 77% | 8.13, 7.95 | 8.04 |

The six-worker queue gave the highest observed mean. The first baseline response was slower than the second, and the eight-worker means were close. These short runs do not establish a consistent speedup or a sustained token rate.

### Concurrent requests

In a separate [two-slot test](checked/iq2-pair/results.jsonl), two clients sent the same fixed prompt concurrently with prompt caching disabled. Each slot had a 2,048-token context. Both responses matched the reference in both rounds. The [combined throughput](checked/iq2-pair/batches.jsonl) was 3.33 and 2.81 output tokens/s, calculated as 64 generated tokens divided by elapsed wall time including prompt processing, HTTP and queuing. Each slot decoded at 2.63 tokens/s in round one and 2.27 in round two. CPU limits changed from 27% to 22% and from 22% to 20%. These are separate requests sharing one server. A single stream still generates tokens sequentially.

With the IQ2 model selected, reproduce the comparison and the concurrency test in separate output directories.

```sh
python3 llm/fast/build.py --workers
python3 bench/mtp/check.py bench/checked/new-queue --blocks 10 --modes resident workers \
  --threads 6 --fa off --poll 10 --cooldown 0 --repeats 2 \
  --reference bench/checked/quant2/cpu-8-10-0.txt
python3 bench/mtp/check.py bench/checked/new-pair --blocks 10 --modes resident \
  --parallel 2 --fa off --poll 10 --cooldown 0 --repeats 2 \
  --reference bench/checked/quant2/cpu-8-10-0.txt
```

### CPU kernel comparison

The [standalone test](../llm/fast/test_workers.cpp) checked both projection shapes with IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS weights and one, four, six and eight threads. It includes a repeated expert ID, a masked slot and both boundary IDs. All 32 output tensors matched the original CPU plugin byte for byte. Run the following in a subshell after building the worker plugin.

```sh
(
set -e
src="$HOME/src/llama.cpp"
bin="$src/build-host/bin"
dest=llm/fast/build
clang++ -std=c++17 -O2 -I"$src/ggml/include" llm/fast/test_workers.cpp \
  -L"$bin" -lggml -lggml-base -Wl,-rpath,"$bin" -o "$dest/test_workers"
"$dest/test_workers" "$bin/libggml-cpu.so" > "$dest/reference.bin"
"$dest/test_workers" "$PWD/$dest/workers/libggml-cpu.so" > "$dest/workers.bin"
cmp "$dest/reference.bin" "$dest/workers.bin"
)
```

## CPU weight repacking

The [Cloud Codes analysis](https://www.youtube.com/watch?v=gn29n8g6ed8) points to [Junk GPU Lab’s CPU benchmark](https://www.youtube.com/watch?v=Uzqa1tA9m38). The original description reports 18.8 decode tokens/s on a 14-core Xeon E5-2690 v4 with 80 GB of RAM. The author used ik_llama.cpp, Q4_K_M, repacking, fused MoE and disabled memory mapping, with 512 prompt tokens and 128 generated tokens in llama-bench. Several variables differ from this Mac. The reported rate cannot isolate the effect of repacking.

Here I tested the local llama.cpp implementation while retaining memory mapping for the IQ2 model. The [first warm-up](checked/iq2-repack-ab/repacked-6-10.log) with `--repack` showed CPU support for repacking but no repacked weight allocation. With `--no-host --repack`, the [loader](checked/iq2-repack-host/repacked-6-10.log) allocated 378 MiB in CPU_REPACK. The benchmark checks this allocation separately from the CPU feature flags. Both modes used six workers, ten GPU blocks, 3,225.71 MiB of GPU weights, two graph segments, a four-token warm-up and one server slot.

| Test order | Mode | CPU speed limit by request | Prompt tokens/s | Decode tokens/s |
|---|---|---|---|---|
| 1 | repacked | 100% → 100%, 100% → 100% | 19.13, 18.78 | 8.42, 9.00 |
| 2 | workers | 85% → 62%, 60% → 47% | 17.84, 14.82 | 8.35, 7.46 |

[All four responses](checked/iq2-repack-host/results.jsonl) matched the IQ2 CPU reference. Each used the same 25-token prompt and 32-token greedy response with 31 timed decode steps. The CPU speed limit fell during the second configuration. The repacked mean of 8.71 tokens/s was close to the [earlier worker mean](checked/iq2-queue-ab/results.jsonl) of 8.72 at 100% CPU limits. These short tests provide no clear evidence of a speedup. Repacking remains optional.

For blocks 0–29 in the first IQ2 shard, summing encoded tensor sizes and counting 8/256 of each routed expert tensor gives the following estimate. It excludes embeddings, the output layer, GPU blocks, activations and caches.

| CPU weight group | Logical MiB per decode step |
|---|---:|
| Q4_K | 378.00 |
| Q6_K | 300.23 |
| Q8_0 | 228.17 |
| Other non-routed weights | 122.68 |
| Selected routed experts | 197.63 |
| Total | 1,226.71 |

The three quantized non-routed groups account for 73.9% of estimated active CPU weight bytes. Routed experts account for 16.1%. These percentages describe logical weight volume. The [subsequent decode profile](profiles/README.md) measures elapsed time for these projections separately. Physical memory traffic remains unmeasured.

To repeat the comparison with the IQ2 shard selected and the worker plugin built, use a new output directory. Reverse the mode order in a separate run to check for order effects.

```sh
python3 bench/mtp/check.py bench/checked/new-repack --blocks 10 --modes repacked workers \
  --threads 6 --fa off --poll 10 --cooldown 0 --repeats 2 \
  --reference bench/checked/quant2/cpu-8-10-0.txt
```

## Fused CPU expert projections

The [ik_llama.cpp CPU implementation](https://github.com/ikawrakow/ik_llama.cpp/blob/cbccaf356e139553a06ad11f0ff22e77378ab524/ggml/src/ggml.c#L20020) combines the gate and up projections and activation. Telluda’s [local adaptation](../llm/fast/fused_moe.h) quantizes one input once, distributes paired 64-row tiles across the CPU pool and applies the host SwiGLU routine to thread-local results. The down projection stays separate. The code uses the original llama.cpp dot products. It requires matching IQ2_XXS or IQ2_XS weights, eight selected experts, one token and no external use of either intermediate. Other graphs fall back to ordinary execution.

After cooling, macOS reported a 100% CPU speed limit before and after a [synthetic six-worker test](checked/iq2-fused-ab/kernel.csv). Each type used eight distinct experts with repeated input and weights. After three warm-up calls per mode, 12 pairs alternated the execution order. Each observation averaged ten graph executions. Marking the gate as an output forces the unfused path. The test checks the intermediate and compares final outputs byte for byte.

| Type | Median unfused µs | Median fused µs | Pairs favoring fusion |
|---|---:|---:|---:|
| IQ2_XXS | 490.99 | 480.36 | 7/12 |
| IQ2_XS | 480.34 | 481.72 | 6/12 |

These small mixed differences do not establish a consistent speedup. The earlier [full-model test](checked/iq2-fused-ab/results.jsonl) matched the CPU reference on all four responses. The CPU speed limit fell from 79% to 45% during fused execution and from 37% to 27% during the baseline. The [reverse run](checked/iq2-fused-ba/results.jsonl) stopped after one baseline request to allow cooling. The [fresh IQ2 benchmark](#fresh-iq2-benchmark) below repeats the comparison after CPU recovery.

```sh
python3 llm/fast/build.py --workers
llm/fast/test_workers.sh
TELLUDA_FUSED_MOE=1 llm/fast/build/test_workers "$PWD/llm/fast/build/workers/libggml-cpu.so" --bench
```

## Fresh IQ2 benchmark

On 15 December 2026, the Mac reported a 100% CPU speed limit before the first run. I tested Qwen4-35B-A3B UD-IQ2_XXS with six CPU workers, ten GPU blocks, 3,225.71 MiB of GPU weights, one server slot and no weight repacking. The server logs confirmed that both modes used the worker queue and only `fused` activated gate, up and SwiGLU fusion. Each server generated four warm-up tokens, then answered the same 25-token prompt twice with prompt caching disabled and greedy decoding.

### First run

The [request records](checked/iq2-fresh-ab/results.jsonl) show 100% CPU speed limits before and after all four requests. The benchmark samples the boundaries of each request, so a brief change during generation could go undetected.

| Mode | Decode tokens/s | Mean decode tokens/s | End-to-end tokens/s |
|---|---:|---:|---:|
| [workers](checked/iq2-fresh-ab/workers-6-10.log) | 9.43, 9.58 | 9.50 | 6.85 |
| [fused](checked/iq2-fresh-ab/fused-6-10.log) | 9.34, 9.43 | 9.38 | 6.75 |

Prompt processing provided the first token. Each decode rate divides 31 by the server’s decode time in seconds. The means use rates calculated before rounding. End-to-end rates divide 64 generated tokens by the [combined request time](checked/iq2-fresh-ab/batches.jsonl) including prompt processing and HTTP overhead. The 1.3% lower mean with fusion is too small to establish a consistent difference with two requests per mode.

### Reverse order

In the [second run](checked/iq2-fresh-ba/results.jsonl), fusion produced 9.25 and 9.65 tokens/s with CPU speed limits of 100% → 97% and 100% → 89%. The worker baseline produced 8.12 and 8.90 tokens/s at 62% → 52% and 64% → 56%. Both baseline requests exhausted the cooldown period. The unequal limits prevent a direct comparison, so these observations are excluded from the first table.

Across both orders all eight generated responses matched the [IQ2 CPU reference](checked/quant2/cpu-8-10-0.txt) byte for byte. All 16 SSM checks passed. This test covers a single prompt and short responses.

### Reproduction

With `QWEN_MODEL` set to the first IQ2 shard and the worker plugin built, run each command in a fresh output directory. The benchmark waits up to 120 seconds before each request for the CPU speed limit to reach 100%. It records the request even if that wait expires.

```sh
for order in ab ba; do
  if [ "$order" = ab ]; then set -- workers fused; else set -- fused workers; fi
  python3 bench/mtp/check.py "bench/checked/new-fresh-$order" --blocks 10 --modes "$@" \
    --threads 6 --fa off --poll 10 --cooldown 120 --repeats 2 \
    --reference bench/checked/quant2/cpu-8-10-0.txt
done
```

## Native IQK kernels

The optional [IQK build](../README.md#native-iqk-kernels) calls [ik_llama.cpp's matrix multiplication implementation](https://github.com/ikawrakow/ik_llama.cpp/blob/cbccaf356e139553a06ad11f0ff22e77378ab524/ggml/src/iqk/iqk_mul_mat.cpp#L882). It compiles the external source locally and exports three functions from a separate dynamic library. The original llama.cpp backend and Telluda GPU plugin retain their own tensor objects and allocators.

The [host code](../llm/fast/iqk_host.h) assigns independent expert tiles to the existing thread pool. Each IQK call uses a single worker within its tile. The [bridge](../llm/fast/iqk_bridge.cpp) converts the host's 292-byte Q8_K blocks to the fork's 296-byte layout, including its extra scaled sum. It preserves the quantized activation values. The optional dense path converts FP32 input to Q8_2_X4, using smaller quantization groups than host Q8_K. It applies only to compatible single-vector Q4_K and Q6_K projections. Both modes keep ten complete IQ2 blocks and the output layer on the Radeon.

### Numerical checks

The [test driver](../llm/fast/test_iqk.py) compares each output tensor against the original CPU plugin. Each value below is the largest ratio of the Euclidean norm of the difference to the Euclidean norm of the reference. The synthetic inputs use a fixed seed and one, four, six and eight CPU threads. Expert tests use both projection shapes, including a repeated expert and a masked slot. Dense tests use 512 output rows and input widths 256, 2,048 and 8,192.

| Weight format | Output tensors | Maximum relative L2 error |
|---|---:|---:|
| IQ2_XXS | 8 | 2.212 × 10⁻⁷ |
| IQ2_XS | 8 | 2.222 × 10⁻⁷ |
| IQ2_S | 8 | 2.895 × 10⁻⁷ |
| IQ3_XXS | 8 | 2.566 × 10⁻⁷ |
| Q4_K | 12 | 0.00531 |
| Q6_K | 12 | 0.00517 |

The regression limits of 10⁻⁶ for the expert tests and 0.02 for the dense tests are local test tolerances. These checks do not measure language model quality.

### Full-model IQK comparison

The [six checked requests](checked/iq2-ik-ab/results.jsonl) used UD-IQ2_XXS, six CPU threads, ten GPU blocks, one slot, a 25-token prompt, four warm-up tokens and 32 generated tokens. Rates cover the 31 decode steps following the first token. The benchmark checked actual kernel dispatch from each server log. All six responses matched the same [CPU reference](checked/quant2/cpu-8-10-0.txt) byte for byte, and all 12 GPU SSM checks passed.

| Test order | Mode | CPU speed limit by request | Decode tokens/s |
|---|---|---|---|
| 1 | [iqk](checked/iq2-ik-ab/iqk-6-10.log) | 35% → 31%, 31% → 29% | 5.05, 4.79 |
| 2 | [workers](checked/iq2-ik-ab/workers-6-10.log) | 27% → 27%, 29% → 27% | 3.91, 4.04 |
| 3 | [iqk-all](checked/iq2-ik-ab/iqk-all-6-10.log) | 25% → 25%, 27% → 27% | 3.57, 3.93 |

Every request exhausted the 30-second cooldown. The CPU speed limits varied with test order. These results establish that the kernels executed on this model and reproduced the fixed text. The timings cannot establish a speed advantage over the worker baseline. The earlier 9.50 tokens/s worker result used a 100% CPU limit at both measurement boundaries.

With both plugins built and the first IQ2 shard selected, reproduce the diagnostic run in a fresh directory.

```sh
python3 bench/mtp/check.py bench/checked/new-ik --blocks 10 --modes iqk workers iqk-all \
  --threads 6 --fa off --poll 10 --cooldown 30 --repeats 2 \
  --reference bench/checked/quant2/cpu-8-10-0.txt
```

### IQK rerun after CPU recovery

The [rerun](checked/iq2-ik-fresh/results.jsonl) began with a 100% macOS CPU speed limit. It used the same IQ2 model, six threads, ten GPU blocks, fixed 25-token prompt, one slot, four-token warm-up and two greedy 32-token responses per mode. The cooldown allowance increased from 30 to 90 seconds per request. All six responses matched the CPU reference byte for byte, and all 12 GPU SSM checks passed.

| Mode in test order | CPU speed limit before → after each request | Decode tokens/s | Mean decode tokens/s | End-to-end tokens/s |
|---|---|---:|---:|---:|
| [IQK experts](checked/iq2-ik-fresh/iqk-6-10.log) | 100% → 100%, 100% → 100% | 8.61, 8.58 | 8.59 | 6.30 |
| [Worker baseline](checked/iq2-ik-fresh/workers-6-10.log) | 100% → 100%, 100% → 85% | 8.12, 7.41 | 7.76 | 5.62 |
| [IQK experts and dense projections](checked/iq2-ik-fresh/iqk-all-6-10.log) | 83% → 68%, 75% → 60% | 8.81, 8.80 | 8.81 | 6.44 |

Means use unrounded rates from 31 timed decode steps per response. End-to-end throughput divides 64 generated tokens by the [combined request duration](checked/iq2-ik-fresh/batches.jsonl), including prompt processing and HTTP. Both combined IQK requests exhausted their cooldown. The combined mode had the highest observed mean, but the different CPU limits, fixed test order and two responses per mode preclude a reliable speedup estimate.
