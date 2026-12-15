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

IQ2 was faster in these throttled tests. Its mean Telluda rate of 3.50 tokens/s was similar to its CPU mean of 3.58 tokens/s. The sample size, background load and changing CPU limits preclude an estimate of full-speed performance. Reproduce the test with the [launcher instructions](../README.md#keep-six-complete-blocks-on-the-gpu) and `--cooldown 0` to skip waiting for CPU recovery.
