# Phase 1 initial notes

## Completed
- Reused the existing Ray + vLLM PP=2 stack across 10.107.1.5 and 10.107.1.6.
- Added a clean experiment workspace under `/root/experiment`.
- Added a workload runner and a cross-node transfer microbenchmark.

## First observations
1. The cross-node link behaves like a weak interconnect: point-to-point GPU transfer was about 0.94-0.96 Gbps over 1.25-10 MiB payloads.
2. For Qwen2.5-3B-Instruct under PP=2, decode dominates wall-clock time once generation length grows. In the first sweep, 128 generated tokens took about 7.5-8.4 s of decode time, while prefill stayed around 0.07-0.20 s after warmup-like effects.
3. Increasing prompt size from about 157 to about 1053 actual prompt tokens had a much smaller effect than increasing generation length from 32 to 128 tokens.

## Why this matters
- Observation 1 makes boundary-activation compression experimentally meaningful in this environment.
- Observation 2 suggests that KV-cache policy will likely matter more for long decode workloads, while activation compression should be most visible on the prefill side or at stage boundaries.
- These are only first-pass observations; the next step is to repeat them with controlled warmup, larger models, and explicit weak-network experiments before turning them into a runtime policy.