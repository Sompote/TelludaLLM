# Reducing Qwen4 single-stream latency

The [11-block trace](../iq2-11-trace/steps.csv) measured 47.18 ms in ordinary CPU matrix products and 20.01 ms in routed expert products per decode step. We tested two changes on the Intel Core i9-9880H and Radeon Pro 5500M with the IQ2_XXS model. Both are optional.

## Packing CPU input rows

The [llama.cpp proposal by lenny76](https://github.com/ggml-org/llama.cpp/pull/29308) assigns each activation row to one CPU thread. Splitting a short row across cores can make multiple threads write to the same cache line. The [Telluda adaptation](../../../llm/fast/rowpack.patch) restricts this change to short FP32 inputs packed into Q8_K or Q8_0 during single-token generation. Each output matrix still uses the full worker team. Expert down projections can pack eight independent input rows in parallel. The original barrier protects the packed data before the dot products start.

### Isolated CPU measurements

The [paired data](paired.csv) contain ten trials per shape, with six threads and polling disabled. The [harness](../../../llm/fast/test_dense.cpp) alternates which backend runs first, compares every output byte and times the full graph divided by its matrix count. It uses 128 synthetic weight rows repeated at distinct addresses, with fixed-seed FP32 inputs. The ratio is the median of worker time divided by rowpack time within each pair. A value above one favors rowpack.

| Type and input width × output rows | Time ratio | Faster pairs |
|---|---:|---:|
| Q4_K 2048 × 12288 | 0.984 | 5/10 |
| Q6_K 4096 × 2048 | 1.055 | 7/10 |
| Q6_K 2048 × 8192 | 1.047 | 7/10 |
| Q4_K 256 × 8192 | 1.024 | 6/10 |
| Q6_K 2048 × 512 | 1.069 | 8/10 |
| Q8_0 8192 × 260 | 1.006 | 5/10 |
| Q8_0 2048 × 512 | 1.131 | 9/10 |
| Q8_0 512 × 2048 | 0.908 | 4/10 |

The largest projection showed no consistent benefit. All 80 measured comparisons matched byte for byte. These short trials did not record clock changes within each pair.

### Full model

Each server used 11 GPU blocks, six CPU workers, one slot, flash attention off and a four-token warm-up. The fixed [greedy request](../../mtp/ask.py) has a 25-token prompt and 32 output tokens, with prompt caching disabled. Decode latency divides the server evaluation time by the 31 tokens produced after prefill. CPU limits are macOS readings before and after each request.

| [Run order](../iq2-11-rowpack/results.jsonl) | CPU limit (%) | Tokens/s | ms/token |
|---|---:|---:|---:|
| rowpack 1 | 39 → 35 | 5.42 | 184.50 |
| rowpack 2 | 33 → 29 | 5.07 | 197.11 |
| workers 1 | 27 → 25 | 3.74 | 267.36 |
| workers 2 | 25 → 22 | 3.29 | 304.14 |

These requests used `--poll 10`. The CPU speed limit dropped throughout the test, so these data cannot establish an end-to-end benefit from row packing. The [previous worker run](../iq2-11-recheck/results.jsonl) reached 9.42 tokens/s with 100% at both endpoints.

### Repeat with 100% CPU limits

In a [fresh comparison](../iq2-11-rowpack-fresh/results.jsonl), macOS reported 100% before and after all four requests. Each mode used the same protocol as above with `--cooldown 15`. The table pools the 62 decode steps per mode across both requests.

| Mode in run order | Run 1 (tokens/s) | Run 2 (tokens/s) | Pooled tokens/s | Mean ms/token |
|---|---:|---:|---:|---:|
| rowpack | 6.86 | 8.65 | 7.65 | 130.71 |
| workers | 6.83 | 8.26 | 7.48 | 133.68 |

Row packing reduced mean latency by 2.97 ms/token (2.22%) in this sample. The difference between successive requests within each mode was larger. The fixed order and two repeats per mode limit the evidence for a consistent gain. All four responses matched the CPU reference and passed both GPU checks.

## Draft length

The [Qwen4 Metal proposal](https://github.com/ggml-org/llama.cpp/pull/34663) tests shorter drafts to reduce speculative work. Its measurements used Apple Silicon. Here we vary the proposal length in Telluda's `mtp-dense` mode with `--poll 0`. The same Radeon holds the prediction block, output layer and 11 active transformer blocks at every depth. This avoids the memory placement change in the [earlier one-token test](../iq2-11-mtp1/mtp-6-10.log).

| Draft limit in run order | Accepted per request | CPU limits (%) | Tokens/s | ms/token |
|---|---:|---|---|---|
| [1](../iq2-11-depth-1/results.jsonl) | 14/16 | 39 → 33, 33 → 27 | 6.83, 5.05 | 146.31, 197.89 |
| [3](../iq2-11-depth-3-repeat/results.jsonl) | 21/26 | 22 → 22, 22 → 20 | 3.65, 3.48 | 273.92, 287.03 |
| [2](../iq2-11-depth-2-repeat/results.jsonl) | 18/23 | 22 → 20, 20 → 20 | 2.20, 3.07 | 454.76, 326.13 |

One-token drafting had the highest acceptance fraction and the highest CPU limits. Three-token drafting produced the largest number of accepted tokens. With only two repeats per configuration on one prompt, these results do not establish the best draft length. All six draft responses matched the [CPU reference](../../checked/quant2/cpu-8-10-0.txt) byte for byte. The standalone Radeon convolution check passed before and after each request.

Keep `workers` as the default. Moving from the previous 105.17 ms/token to 15 tokens/s would require saving 38.50 ms/token. Even eliminating the full 20.01 ms expert cost in the earlier trace would leave a substantial gap. Changes to ordinary projections and GPU execution remain important.

## Reproduction

Follow the [host build and IQ2 setup](../../../README.md#quick-start) first. Run these commands from the repository root. The harness expects fresh output directories.

```sh
python3 llm/fast/build.py --workers
python3 llm/fast/build.py --rowpack
python3 llm/fast/build.py --dense
llm/fast/test_workers.sh --rowpack
llm/fast/test_dense.sh 6 --rowpack > llm/fast/build/rowpack.csv
python3 llm/fast/summarize_dense.py llm/fast/build/rowpack.csv
python3 bench/mtp/check.py bench/profiles/new-rowpack --blocks 11 --modes rowpack workers \
    --threads 6 --fa off --poll 10 --repeats 2 --cooldown 5 \
    --reference bench/checked/quant2/cpu-8-10-0.txt
for depth in 1 3 2; do
    python3 bench/mtp/check.py "bench/profiles/new-depth-$depth" --blocks 11 --modes mtp-dense \
        --draft-max "$depth" --threads 6 --fa off --poll 0 --repeats 2 --cooldown 0 \
        --reference bench/checked/quant2/cpu-8-10-0.txt || break
done
```

The short waits reproduce these diagnostic runs. For a controlled comparison, alternate the order, allow the system to recover between runs and compare trials with equivalent CPU limits. An [interrupted three-token warm-up](aborted-warmup.log) produced no measured requests. The benchmark now waits up to three seconds for the asynchronous draft acceptance log before validating the configuration.
