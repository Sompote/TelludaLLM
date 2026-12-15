# Qwen4-35B-A3B method comparison

**Use six CPU workers and ten IQ2 blocks on the Radeon as the baseline.** In the [same-session comparison](checked/iq2-fresh-ab/results.jsonl), the worker queue averaged 9.50 decode tokens/s and fused MoE averaged 9.38. Fusion had the highest mean when pooling qualifying requests across sessions, but it had only two qualifying requests. The evidence does not establish a consistent winner.

## IQ2 at a reported 100% CPU speed limit

The table includes every saved single-slot IQ2 request that reproduced the CPU text and had a 100% macOS CPU speed limit immediately before and after measurement. A limit reading does not measure actual clock frequency during the request. Each test used the same 25-token prompt, greedy decoding, 32 output tokens, polling at 10 and flash attention off. Every row except CPU only uses Telluda to run the last ten blocks and output layer on the Radeon. The method column describes the CPU implementation.

| Method | Threads | Requests | Prompt tokens/s | Mean decode tokens/s | Decode range | End-to-end tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| [Fused gate, up and SwiGLU](RESULTS.md#fresh-iq2-benchmark) | 6 | 2 | 18.54 | 9.38 | 9.34–9.43 | 6.75 |
| [Shared worker queue](RESULTS.md#parallel-cpu-workers) | 6 | 5 | 18.12 | 8.91 | 8.12–9.58 | 6.48 |
| [Worker queue with repacked weights](RESULTS.md#cpu-weight-repacking) | 6 | 2 | 18.95 | 8.71 | 8.42–9.00 | 6.45 |
| [IQK expert and dense kernels](checked/iq2-compare-cpu/results.jsonl) | 6 | 1 | 17.26 | 8.60 | One request | 6.33 |
| [IQK expert kernels](RESULTS.md#iqk-rerun-after-cpu-recovery) | 6 | 2 | 17.94 | 8.59 | 8.58–8.61 | 6.30 |
| [Shared worker queue](checked/iq2-queue-ba8/results.jsonl) | 8 | 2 | 18.34 | 8.11 | 8.07–8.15 | 6.06 |
| [CPU only](checked/iq2-compare-cpu/results.jsonl) | 6 | 2 | 23.97 | 7.72 | 7.51–7.93 | 6.29 |
| [Standard resident blocks](checked/iq2-queue-ab/results.jsonl) | 6 | 2 | 17.57 | 7.42 | 6.20–8.63 | 5.51 |

Prompt and decode columns are arithmetic means of per-request rates. Decode throughput divides 31 timed steps by the server's decode duration. Prompt evaluation produces the first token. End-to-end throughput divides all generated tokens by the sum of request durations, including prompt evaluation and HTTP overhead. It excludes startup, warm-up and cooldown. These short tests use one prompt and different sessions. Differences in background load, order and sample count limit comparisons.

## New CPU and GPU comparison

The [additional session](checked/iq2-compare-cpu/results.jsonl) ran the three methods below in order with six CPU threads and a 45-second cooldown allowance before each request. All six responses matched the CPU reference. All eight GPU checks passed. This table includes the throttled requests to show the entire session.

| Method | CPU speed limit per request | Prompt tokens/s | Decode tokens/s | Mean time for 32 tokens |
|---|---|---:|---:|---:|
| CPU only | 100% → 100%, 100% → 100% | 23.97 | 7.72 | 5.08 s |
| Telluda + IQK experts and dense projections | 100% → 100%, 100% → 85% | 17.36 | 8.63 | 5.12 s |
| Telluda + shared worker queue | 85% → 72%, 70% → 60% | 16.70 | 8.48 | 5.25 s |

The CPU-only run processed the prompt faster, offsetting its lower decode rate for this short request. [Request duration](checked/iq2-compare-cpu/batches.jsonl) includes HTTP overhead. These results do not predict long-context throughput.

## Other IQ2 tests

- [GPU placement](RESULTS.md#resident-gpu-blocks) averaged 2.84 tokens/s with six blocks and 3.24 with ten at a 20% CPU limit. GPU weight allocation increased from 2,110 to 3,226 MiB.
- [Two concurrent requests](RESULTS.md#concurrent-requests) decoded at 2.63 and 2.27 tokens/s per slot across two rounds. Combined end-to-end throughput was 3.33 and 2.81 tokens/s. CPU limits ranged from 20% to 27%.
- [The reverse-order test](RESULTS.md#reverse-order) recorded a 9.65 tokens/s peak with fused MoE. Its CPU speed limit fell from 100% to 89%. The peak is excluded from the first table.

## IQ3 and earlier methods

These are ranges from the checked IQ3 request files, including unsuccessful reference comparisons. The CPU limits, polling, thread counts and flash attention settings varied. Each text check uses the CPU reference for the same quantization and requested attention setting. A mismatch establishes a difference on this prompt. It does not establish whether either response was better.

| Method | Decode tokens/s | CPU limit range | Exact text matches |
|---|---:|---:|---:|
| CPU only | 1.74–7.19 | 20–100% | 8/8 including reference runs |
| Dense GPU, CPU experts | 7.57 | 87–100% | 0/1 |
| Direct GPU loads | 4.07–6.49 | 31–100% | 0/2 |
| CPU router, direct GPU loads | 4.40–4.62 | 35–45% | 2/2 |
| GPU output layer only | 3.57 | 29–31% | 1/1 |
| GPU expert cache, 640 MiB | 3.14 | 29–37% | 1/1 |
| GPU expert cache, 896 MiB | 1.99–2.03 | 20–25% | 2/2 |
| Six resident GPU blocks | 2.06–2.25 | 20–22% | 0/3 |
| Stream transfer reuse | 1.70–2.23 | 20% | 4/4 |
| Transfer control | 1.31–2.14 | 20% | 5/5 |
| Earlier whole-expert fusion | 1.67 | 20% | 1/1 |
| Earlier fusion verification | 1.33–1.59 | 20% | 2/2 |

The [earlier fusion experiment](RESULTS.md#telluda-transfer-experiment) assigned an entire expert to a thread. The current IQ2 fusion mode shares row tiles. The two implementations have separate labels in the data.

- [Vulkan and MoltenVK](RESULTS.md#vulkanmoltenvk-build-14-dec-2026-2130-2205) lack a comparable checked result. Severe throttling and a [subsequent GPU fault](RESULTS.md#correction-15-dec-2026-0015-the-amd-gpu-was-in-its-faulty-state-from-about-2230-on-14-dec) invalidate the later GPU comparisons, including whole-layer splits.
- [Multi-token prediction](mtp/srv_mtp.log) accepted zero of 279 draft tokens in a separate 96-token trial. It used a different protocol and is excluded from the tables.
- The [initial llama-bench measurements](RESULTS.md#speed-llama-bench--p-64--n-32--r-2--fa-1) used synthetic workloads. They are separate from the HTTP tests.

## Audit trail

Run `python3 bench/compare.py` from the repository root to rebuild [the request-level CSV](comparison.csv) and print qualifying means. The [script](compare.py) checks saved response bytes, GPU SSM check records and decode durations in the server logs. The CSV contains all 32-token requests under `bench/checked` with recorded results, including throttled runs, text mismatches and simultaneous requests. Blank wall times indicate missing or shared batch measurements. The blocks column counts contiguous resident GPU transformer blocks when that placement applies.
