# Precision-aware cross-node LLM inference

## Research target
Study how weight precision, cross-node activation precision, and KV-cache precision interact under weak interconnects, then derive a phase-aware runtime policy from stable empirical regularities.

## Phase 1: establish facts before policy design
1. Measure baseline prefill/decode behavior under pipeline parallel serving.
2. Measure the communication cost of stage-boundary tensors under different effective payload sizes.
3. Sweep workload axes: model size, prompt length, decode length, and batch/concurrency.
4. Only after stable patterns appear, design a lightweight policy over a small set of precision templates.

## Why this order
The policy should be an abstraction of measured regularities, not a hand-written heuristic in search of evidence.