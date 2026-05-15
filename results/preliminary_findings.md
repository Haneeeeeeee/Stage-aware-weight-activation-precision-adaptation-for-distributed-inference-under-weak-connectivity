# Preliminary Findings

## What is already supported by the current experiments

1. **Decode dominates end-to-end latency once output length grows.**
   - On Qwen2.5-3B BF16, increasing output from 32 to 128 tokens raises decode time from about 1.56 s to 6.38?6.56 s, while prefill remains below 0.18 s even at 1.5k-token prompts.
   - This supports a phase-aware policy instead of one static precision choice.

2. **Lower weight precision is not automatically faster on the current backend.**
   - Qwen2.5-3B GPTQ-Int4 decodes at roughly 17 tok/s, slower than BF16 at roughly 19.5?20.5 tok/s under the same harness.
   - A runtime policy should therefore select weight format by *measured backend benefit*, not by nominal bit-width.

3. **Cross-node bandwidth is genuinely weak and stable around 0.95 Gbps for MB-scale payloads.**
   - This makes activation compression highly relevant during prefill-like large transfers.

4. **INT8 activation codec overhead is small for large tensors but not for decode-sized tensors.**
   - Local INT8 quantize+dequantize costs are about 0.60 ms at seq=128, 0.75 ms at seq=512, and 0.97 ms at seq=1024.
   - Using the measured 0.95 Gbps link, halving a 4 MB BF16 payload to ~2 MB INT8 would save roughly 17.6 ms of transfer time before codec overhead, which is very favorable for prefill.
   - At seq=1, codec overhead is about 0.55 ms while payload reduction is only a few KB, so compression is unlikely to help decode.

## What is *not yet* supported on the current environment

1. **KV-cache precision comparisons are blocked by the current software stack.**
   - `fp8`, `fp8_e4m3`, and `fp8_e5m2` all fail during initialization because the available path falls back to an incompatible XFormers implementation; FlashInfer is not installed.

2. **A full BF16 14B sweep is resource-constrained on one 32 GB card.**
   - At max length 2048, vLLM cannot allocate KV blocks; a reduced 1024-length run only succeeds at `gpu_memory_utilization=0.99`.

3. **Activation-specific small-message cross-node benchmarking is unstable in the current NCCL stack.**
   - The previously working MB-scale transfer benchmark succeeds, but newly attempted sub-MB activation-like payload runs hang and should not be mixed into quantitative claims yet.

## Current policy hypothesis

A first policy family suggested by the data is:

- **Prefill + weak cross-node link + large hidden-state payload:** prefer activation compression aggressively; its communication savings dominate codec overhead.
- **Decode + tiny hidden-state payload:** avoid activation compression unless batching makes the payload large enough; codec overhead likely dominates.
- **Weight precision:** choose the empirically best backend/model pair rather than assuming INT4 is faster than BF16.
- **KV-cache precision:** keep as a conditional decision until a supporting backend is available; do not claim results from this machine.

## Resource request if the paper keeps KV-cache as a first-class axis

To finish the originally proposed three-way joint optimization cleanly, the next environment should provide:

- a GPU/backend combination with working FP8 KV-cache support in vLLM,
- FlashInfer or another validated FP8 attention backend,
- at least one larger-memory GPU or multi-GPU setup that can serve 14B-class models with meaningful KV capacity,
- a more stable cross-node communication stack for small-message experiments.
