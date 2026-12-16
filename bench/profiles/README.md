# Where Qwen4 decode time goes

On 16 December 2026, CPU blocks 0–29 took **68–80% of elapsed decode time** across six instrumented requests. Within the CPU stage, ordinary matrix multiplication usually took the most time. In the slowest request, routed expert projections became the largest cost. The Radeon executes blocks 30–39 and the output layer after the CPU produces the hidden state. The next token depends on that output, so both stages contribute to single-stream latency.

## Measurements

Each row describes 31 autoregressive steps. Times are means in milliseconds per step. CPU includes both matrix columns, other operators and instrumentation. GPU includes submission and output retrieval, including the optional extra read. The CPU limit columns give macOS readings before and after each request.

| Trace and request | CPU limit (%) | Tokens/s | Total | CPU | Ordinary matrix | Routed experts | GPU | Other time¹ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [Initial 0](iq2-profile-a/steps.csv) | 100 → 100 | 6.22 | 160.66 | 127.65 | 51.33 | 63.51 | 31.78 | 1.23 |
| [Initial 1](iq2-profile-a/steps.csv) | 100 → 93 | 9.12 | 109.65 | 76.71 | 46.80 | 18.44 | 31.57 | 1.37 |
| [VM 0](iq2-profile-vm/steps.csv) | 100 → 100 | 9.29 | 107.63 | 73.29 | 42.52 | 19.79 | 32.57 | 1.77 |
| [VM 1](iq2-profile-vm/steps.csv) | 100 → 83 | 8.85 | 112.93 | 81.40 | 48.15 | 20.26 | 30.52 | 1.01 |
| [Probe 0](iq2-profile-probe/steps.csv) | 100 → 100 | 8.82 | 113.36 | 77.14 | 46.58 | 19.61 | 35.20 | 1.03 |
| [Probe 1](iq2-profile-probe/steps.csv) | 100 → 100 | 6.79 | 147.38 | 102.30 | 58.38 | 24.80 | 34.82 | 10.26 |

¹ Other time combines preparation of the GPU inputs and the difference between server decode time and timed intervals. In Probe 1, 10.15 ms per step lies outside those intervals. The endpoint speed limits cannot rule out intermediate changes in clock speed or competing work.

### CPU matrix operations

In [VM 0](iq2-profile-vm/profile-6-10.log), the fastest instrumented request, ordinary `MUL_MAT` took 42.52 ms per step. Q4_K accounted for 15.36 ms, Q6_K for 12.51 ms, Q8_0 for 9.54 ms and other types for 5.11 ms. The largest individual weight groups were the 23 `attn_qkv_gate.weight` projections at 12.33 ms and the 23 `ssm_out.weight` projections at 6.46 ms. The [worker queue](../../llm/fast/workers.patch) only accelerates eligible `MUL_MAT_ID` calls. Ordinary projections use the host `ggml_compute_forward_mul_mat` path in this build.

The first two [initial requests](iq2-profile-a/results.jsonl) differed by 51.01 ms per step. Routed expert projections accounted for 45.07 ms of the difference (88%). Their median fell from 63.62 to 18.18 ms. The initial session had no virtual memory counters, so the cause of that spike remains unresolved. Over the timed CPU intervals in VM 0, the process recorded 127,239 faults and zero page-ins. VM 1 recorded zero of both. Fault counts alone cannot establish storage stalls.

### Memory bandwidth remains an open question

Dividing [estimated logical weight sizes](../RESULTS.md#cpu-weight-repacking) by VM 0 operator times gives 24.04 GiB/s for Q4_K, 23.44 GiB/s for Q6_K and 23.35 GiB/s for Q8_0. The similar rates motivate testing bandwidth saturation. They do not measure physical DRAM reads.

A separate [AVX2 scan](../mtp/read_bandwidth.cpp) read 384 MiB sequentially per pass. The [median rates](memory.csv) for 1, 6, 8 and 6 threads in that order were 10.45, 16.09, 15.67 and 18.28 GiB/s. Each series used two warm-ups and 15 measured passes, including thread creation and joining. The CPU speed limit remained below 100% during the 100-second recovery check and read 41% at both test endpoints. This scan cannot establish the bandwidth ceiling for VM 0. Repeat under comparable CPU conditions before attributing latency to DRAM.

### GPU work and output transfer

In VM 0, preparing GPU inputs took 0.075 ms, submitting the GPU graph took 2.775 ms and reading 993,280 bytes of logits took 29.798 ms. These are host intervals. In the tested Telluda runtime, `cudaStreamSynchronize` normally submits work, while `cudaMemcpyAsync` calls `cudaMemcpy`. The staged read in `src/rt.rs::stage_read_from` waits for Metal completion before copying to host memory.

The [probe](../../llm/fast/profile_base.patch) reads four bytes from the same tensor immediately before the ordinary full read. The small read took 31.97 and 30.37 ms per step in the [two requests](iq2-profile-probe/profile-6-10.log). The full read then took 0.45 and 0.75 ms. Most of the delay occurs while draining queued work. The probe adds a synchronization point and cannot distinguish individual GPU kernels from driver or scheduling delays.

### Implications for 15 tokens/s

The latency budget is 66.67 ms. VM 0 would need to save **40.96 ms per step**. Even eliminating all 19.79 ms of CPU routed expert time with everything else fixed would yield only 11.38 tokens/s. The CPU stage alone also exceeds the budget. Start by measuring changes to the Q4_K QKV and Q6_K SSM projections against the same weights and worker count. Collect Metal GPU timings for the remaining blocks and output layer before changing placement. The [current heap](../RESULTS.md) has 221 MiB free, less than the estimated 262 MiB for block 29.

## Reproduction

Use the [local build](../../README.md#build-and-dependencies) with llama.cpp `b59625c` and export `QWEN_MODEL` as in the [IQ2 quick start](../../README.md#quick-start). The test host used the common embedding shard from its IQ3 directory via a symlink, as described in the [quantization comparison](../RESULTS.md#two-bit-versus-three-bit-qwen4). Run from the repository root in zsh or bash with the server stopped.

```sh
python3 llm/fast/build.py --profile
for name in ordinary probe; do
    dest="bench/profiles/new-$name"
    args=()
    if [ "$name" = probe ]; then args=(--probe-logits); fi
    python3 bench/mtp/check.py "$dest" --blocks 10 --modes profile "${args[@]}" \
        --threads 6 --fa off --poll 10 --cooldown 30 --repeats 2 \
        --reference bench/checked/quant2/cpu-8-10-0.txt
    python3 bench/mtp/profile_decode.py "$dest/profile-6-10.log" --csv "$dest/steps.csv"
done
```

Each server generated four warm-up tokens, then answered the [same 25-token prompt](../mtp/ask.py) twice with greedy sampling, no prompt cache and one slot. Prefill supplies token one. The analyzer excludes its logits and divides the remaining 31 steps by the server's decode time. All six profiles and two [uninstrumented controls](iq2-profile-a/results.jsonl) matched the [CPU text](../checked/quant2/cpu-8-10-0.txt) byte for byte and passed the Radeon SSM check before and after generation. The controls reached 8.40 and 8.75 tokens/s with different CPU limits. These short trials cannot establish profiler overhead or sustained throughput.

The [CPU patch](../../llm/fast/profile_cpu.patch) measures elapsed time on thread zero across existing node barriers. Barrier intervals are already included and do not measure aggregate worker idle time. The [scheduler patch](../../llm/fast/profile_base.patch) times each CPU and GPU segment. The [analyzer](../mtp/profile_decode.py) checks for 90 CPU routed projections per step with ten GPU blocks, or 87 with eleven. The CSV columns use microseconds for times, including the `op/` columns. Logs omit local directory prefixes. These diagnostic runs are separate from the [throughput comparison](../COMPARISON.md).

To repeat the separate memory scan, record both CPU limits and use the median of each series.

```sh
clang++ -std=c++17 -O3 -mavx2 bench/mtp/read_bandwidth.cpp -o llm/fast/build/read_bandwidth
pmset -g therm
llm/fast/build/read_bandwidth > bench/profiles/new-memory.csv
pmset -g therm
```

## Increasing the GPU workload

The IQ2 launcher can move one or four additional complete blocks to the Radeon. In the 11-block configuration, block 29 fits by raising the single private heap from 3,500 MiB to the reported Metal buffer limit of 3,584 MiB. The [memory breakdown](blocks-11/workers-6-10.log) showed only 40 MiB free in this heap at shutdown. Larger contexts, batches or additional slots may exceed that margin.

With 14 blocks, the CPU runs blocks 0–25. The first pool holds blocks 26–33 and the second holds blocks 34–39 and the output layer. Telluda presents two 2,450 MiB private heaps as CUDA0 and CUDA1 on one Radeon. The [server log](blocks-14/workers-6-10.log) shows three graph segments, with 2,168.19 and 2,109.61 MiB of weights assigned to the two GPU pools. Both use the same Metal command queue. Consecutive blocks still depend on each other.

| GPU blocks | GPU model weights (MiB) | CPU speed limits per request (%) | Decode tokens/s | Mean tokens/s | Mean ms/step |
|---|---:|---|---|---:|---:|
| [10](blocks-10/results.jsonl) | 3,225.71 | 31 → 27, 27 → 25 | 4.16, 3.62 | 3.89 | 258.24 |
| [11](blocks-11/results.jsonl) | 3,487.85 | 33 → 33, 31 → 29 | 4.76, 4.80 | 4.78 | 209.25 |
| [14](blocks-14/results.jsonl) | 4,277.80 | 29 → 27, 27 → 25 | 4.29, 4.06 | 4.17 | 239.82 |

The [first 14-block trial](blocks-14-warmup/workers-6-10.log) ended after warm-up and contributed no measurements. The subsequent runs used the uninstrumented worker plugin in the order 11, 10, 14 on 16 December 2026. Each used one slot, a 4,096-token context, a four-token warm-up and two identical 32-token greedy requests. Means use the unrounded server timings for 31 decode steps per response, excluding prefill. All six outputs matched the CPU text byte for byte. The standalone Radeon SSM check passed before and after each request.

Eleven blocks had the highest observed mean and the least CPU throttling. The small sample and unequal CPU limits prevent attributing the difference to GPU placement alone. These runs used the earlier ten-block default. The current launcher defaults to eleven IQ2 blocks. To repeat, export the IQ2 model path and build the worker plugin as in [Quick start](../../README.md#quick-start), then run the following with fresh output directories.

```sh
for blocks in 11 10 14; do
    python3 bench/mtp/check.py "bench/profiles/new-blocks-$blocks" \
        --modes workers --blocks "$blocks" --threads 6 --fa off --poll 10 \
        --cooldown 10 --repeats 2 --reference bench/checked/quant2/cpu-8-10-0.txt
done
```

## Eleven-block experiments

On 16 December 2026 the [ordinary worker run](blocks-11-fresh/results.jsonl) with eleven blocks on the GPU averaged 9.17 decode tokens/s and 109.11 ms per generated token after prefill. The 15 tokens/s target allows 66.67 ms, leaving a gap of 42.44 ms. The [instrumented run](iq2-11-trace/steps.csv) measured 78.61 ms in the CPU stage alone. Of that time, 47.18 ms went to ordinary matrix products and 20.01 ms to routed expert projections. GPU submission and result retrieval took a further 32.45 ms.

The experimental multi-token prediction (MTP) path proposes up to three tokens and verifies them with the main model. It uses a 2,100 MiB pool for the first seven GPU blocks and a 2,250 MiB pool for the last four, prediction head and output. The two model buffers total 3,952.09 MiB. The [log](iq2-11-compare/mtp-6-0.log) confirms that the hidden states for prediction stayed on the device. The CPU [batch queue](../../llm/fast/batch.patch) uses the existing per-expert row mapping and scratch space. It preserves the host tiled implementation where applicable.

| Run | CPU speed limit (%) | Tokens/s | ms/token | Draft tokens accepted |
|---|---|---:|---:|---:|
| [Workers, poll 10](blocks-11-fresh/results.jsonl) | 100 → 100 | 8.95 | 111.70 | — |
| [Workers, poll 10](blocks-11-fresh/results.jsonl) | 100 → 91 | 9.39 | 106.51 | — |
| [Profile, poll 10](iq2-11-trace/results.jsonl) | 100 → 100 | 8.87 | 112.73 | — |
| [Workers, poll 0](iq2-11-compare/results.jsonl) | 56 → 45 | 7.38 | 135.47 | — |
| [Workers, poll 0](iq2-11-compare/results.jsonl) | 41 → 35 | 5.96 | 167.79 | — |
| [MTP with batch queue, poll 0](iq2-11-compare/results.jsonl) | 27 → 22 | 3.60 | 278.11 | 21/26 |
| [MTP with batch queue, poll 0](iq2-11-compare/results.jsonl) | 22 → 22 | 3.45 | 289.89 | 21/26 |

Each request used six workers, one slot, a 4,096-token context, the same 25-token greedy prompt and a 32-token response. Each server first generated four warm-up tokens. The reported denominator is 31 output tokens after prefill, regardless of how many verification passes produced them. All tested responses matched the CPU text byte for byte and passed the standalone Radeon convolution check before and after each request. Different CPU limits preclude a controlled speed comparison. Acceptance of 21/26 draft tokens on this prompt does not establish a speedup or generalize to other prompts.

Two earlier development trials are included for diagnosis. [One-token drafting](iq2-11-mtp1/mtp-6-10.log) placed the prediction block on the CPU, fell back to host storage after a 64 MiB device allocation failed and reached 4.63 tokens/s with 14/16 accepted. [Three-token drafting before adding the queue](iq2-11-mtp3/results.jsonl) reached 6.27 tokens/s with 21/26 accepted. Both trials ran under CPU throttling.

Rebuild the worker and profile plugins with the [IQ2 model path](../../README.md#quick-start) exported. The commands below use fresh output directories. Inspect the speed limits in each results file before interpreting differences.

```sh
python3 llm/fast/build.py --workers
llm/fast/test_workers.sh
python3 llm/fast/build.py --profile
python3 bench/mtp/check.py bench/profiles/new-11-trace --blocks 11 --modes profile \
    --threads 6 --fa off --poll 10 --cooldown 25 --reference bench/checked/quant2/cpu-8-10-0.txt
python3 bench/mtp/profile_decode.py bench/profiles/new-11-trace/profile-6-10.log
python3 bench/mtp/check.py bench/profiles/new-11-compare --blocks 11 --modes workers mtp \
    --threads 6 --fa off --poll 0 --cooldown 25 --repeats 2 --reference bench/checked/quant2/cpu-8-10-0.txt
```
