# AVX2 CPU projection measurements

The [eleven-block profile](../iq2-11-trace/steps.csv) attributed 47.18 ms per generated token to ordinary CPU matrix products and 20.01 ms to routed expert projections. The [AVX2 implementation](../../../llm/fast/dense_avx2.h) reuses unpacked Q4_K and Q6_K weights across up to four input columns. This helps when the model verifies several draft tokens together. Ordinary decoding supplies only one column, so it cannot benefit from this reuse.

## Paired CPU tests

The table gives the median of ten paired time ratios per cell, computed as worker time divided by dense time. Values above 1 favor the dense plugin. The [six-thread data](paired.csv) and [four-thread data](paired-4.csv) also contain the absolute times in microseconds. Each row describes one matrix by input width and number of output rows.

| Weight type and dimensions | 6 threads, 1 token | 6 threads, 2 tokens | 6 threads, 3 tokens | 6 threads, 4 tokens | 4 threads, 1 token | 4 threads, 4 tokens |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K 2048 × 12288 | 0.950 | 1.224 | 1.317 | 1.356 | 1.085 | 1.450 |
| Q6_K 4096 × 2048 | 0.963 | 1.226 | 1.341 | 1.503 | 0.912 | 1.556 |
| Q6_K 2048 × 8192 | 1.045 | 1.095 | 1.329 | 1.399 | 0.927 | 1.568 |
| Q4_K 256 × 8192 | 1.009 | 1.679 | 1.636 | 1.772 | 1.146 | 1.921 |
| Q6_K 2048 × 512 | 1.117 | 0.954 | 0.968 | 0.981 | 1.071 | 1.041 |

For the first four shapes, the dense plugin won all ten four-token comparisons at each thread count. With one token, the largest Q4_K matrix improved in only three of ten six-thread pairs. The plugin delegates the single-token Q6_K 4096 × 2048 case and the multi-token Q6_K 2048 × 512 cases to the original implementation. Variation in these controls illustrates the limits of small timing differences.

The [test program](../../../llm/fast/test_dense.cpp) loaded both CPU plugins into one process on an Intel Core i9-9880H. Each used its own thread pool with polling disabled. For each shape, it quantized 128 synthetic rows and repeated them at distinct addresses across multiple weight tensors. It generated FP32 inputs with a fixed seed, warmed up each backend once, then alternated execution order across pairs. Timing includes graph execution and activation packing, divided by the number of matrix copies. Each timed output matched the reference FP32 bytes across all 400 pairs. Additional untimed cases checked five-token fallback and partial row tiles. CPU frequency was uncontrolled and the harness did not record the speed limit per pair.

## Single-stream generation

These [server measurements](../iq2-11-avx2/results.jsonl) used Qwen4-35B-A3B IQ2_XXS, 29 CPU blocks, 11 Radeon blocks, six threads, one slot, polling disabled and flash attention off. Each mode generated four warm-up tokens before one measured request using the same [25-token greedy prompt](../../mtp/ask.py) with prompt caching disabled. The server returned 32 tokens. Rates count the 31 tokens after prefill divided by decode time. CPU limits are macOS readings immediately before and after the request.

| Mode in run order | CPU limit (%) | Tokens/s | ms/token | Accepted drafts |
|---|---:|---:|---:|---:|
| dense | 43 → 37 | 6.40 | 156.15 | — |
| workers | 31 → 22 | 3.76 | 265.82 | — |
| mtp | 20 → 20 | 3.21 | 311.73 | 21/26 |
| mtp-dense | 27 → 25 | 3.27 | 305.42 | 21/26 |

All four responses matched the [CPU reference](../../checked/quant2/cpu-8-10-0.txt) byte for byte. The standalone Radeon convolution check passed before and after every measured request. Different CPU limits and a single request per mode prevent attributing throughput differences to the kernels. The 15 tokens/s target remains unmet. Keep `workers` for ordinary decoding and use `mtp-dense` to test speculative verification.

## Reproduction

Complete the [host build](../../../README.md#build-and-dependencies) and set `QWEN_MODEL` to the first IQ2 shard as in the [quick start](../../../README.md#quick-start). Run from the repository root with a fresh output directory.

```sh
python3 llm/fast/build.py --workers
python3 llm/fast/build.py --dense
llm/fast/test_dense.sh 6 > llm/fast/build/paired.csv
llm/fast/test_dense.sh 4 > llm/fast/build/paired-4.csv
python3 llm/fast/summarize_dense.py llm/fast/build/paired.csv llm/fast/build/paired-4.csv
python3 bench/mtp/check.py bench/profiles/new-avx2 --modes dense workers mtp mtp-dense \
    --threads 6 --fa off --poll 0 --cooldown 3 --repeats 1 \
    --reference bench/checked/quant2/cpu-8-10-0.txt
```
