# Experiment Summary

## Phase-map averages

### Qwen2.5-3B BF16

| req_prompt | req_output | prompt_mean | prefill_s | decode_s | wall_s | decode_tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 32 | 157.0 | 0.0527 | 1.5603 | 1.6130 | 20.51 |
| 128 | 128 | 157.0 | 0.0525 | 6.3752 | 6.4276 | 20.08 |
| 512 | 32 | 541.0 | 0.1147 | 1.5584 | 1.6731 | 20.53 |
| 512 | 128 | 541.0 | 0.0716 | 6.4907 | 6.5623 | 19.72 |
| 1024 | 32 | 1053.0 | 0.1165 | 1.5878 | 1.7043 | 20.15 |
| 1024 | 128 | 1053.0 | 0.1233 | 6.5604 | 6.6837 | 19.51 |
| 1536 | 32 | 1565.0 | 0.1586 | 1.6186 | 1.7771 | 19.77 |
| 1536 | 128 | 1565.0 | 0.1706 | 6.5533 | 6.7238 | 19.53 |

### Qwen2.5-7B BF16

| req_prompt | req_output | prompt_mean | prefill_s | decode_s | wall_s | decode_tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 32 | 157.0 | 0.0737 | 1.3211 | 1.3948 | 24.22 |
| 128 | 128 | 157.0 | 0.0746 | 5.4659 | 5.5405 | 23.42 |
| 512 | 32 | 541.0 | 0.6479 | 1.3366 | 1.9845 | 23.94 |
| 512 | 128 | 541.0 | 0.6330 | 5.4372 | 6.0702 | 23.54 |
| 1024 | 32 | 1053.0 | 0.5876 | 2.3077 | 2.8953 | 13.87 |
| 1024 | 128 | 1053.0 | 0.4714 | 6.6586 | 7.1300 | 19.80 |
| 1536 | 32 | 1565.0 | 0.4104 | 1.3628 | 1.7732 | 23.48 |
| 1536 | 128 | 1565.0 | 0.4186 | 5.5622 | 5.9808 | 23.01 |

### Qwen2.5-14B BF16 len1024

| req_prompt | req_output | prompt_mean | prefill_s | decode_s | wall_s | decode_tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 32 | 157.0 | 0.1320 | 2.0669 | 2.1989 | 15.48 |
| 128 | 128 | 157.0 | 0.1351 | 8.4802 | 8.6153 | 15.09 |
| 512 | 32 | 541.0 | 0.3556 | 2.0800 | 2.4357 | 15.38 |
| 512 | 128 | 541.0 | 0.2991 | 8.5678 | 8.8669 | 14.94 |

### Qwen2.5-3B GPTQ-Int4

| req_prompt | req_output | prompt_mean | prefill_s | decode_s | wall_s | decode_tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 32 | 157.0 | 0.0572 | 1.7529 | 1.8102 | 18.26 |
| 128 | 128 | 157.0 | 0.0579 | 7.4217 | 7.4796 | 17.25 |
| 512 | 32 | 541.0 | 0.1041 | 1.8294 | 1.9335 | 17.49 |
| 512 | 128 | 541.0 | 0.0867 | 7.5165 | 7.6032 | 17.03 |
| 1024 | 32 | 1053.0 | 0.1246 | 1.8174 | 1.9420 | 17.61 |
| 1024 | 128 | 1053.0 | 0.1284 | 7.4633 | 7.5916 | 17.15 |
| 1536 | 32 | 1565.0 | 0.1670 | 1.8046 | 1.9716 | 17.73 |
| 1536 | 128 | 1565.0 | 0.1788 | 7.5384 | 7.7172 | 16.98 |

## Feasibility / failure cases

| label | status | error |
|---|---|---|
| phase_qwen14b_bf16 | failed | `ValueError('No available memory for the cache blocks. Try increasing `gpu_memory_utilization` when initializing the engine.')` |
| smoke_qwen3b_g32int4 | failed | `RuntimeError('start (0) + length (11008) exceeds dimension size (5504).')` |
| smoke_qwen3b_kv_fp8 | failed | `TypeError("XFormersImpl.__init__() got an unexpected keyword argument 'use_sqrt_alibi'")` |
| smoke_qwen3b_kv_fp8_e4m3 | failed | `TypeError("XFormersImpl.__init__() got an unexpected keyword argument 'use_sqrt_alibi'")` |
| smoke_qwen3b_kv_fp8_e5m2 | failed | `TypeError("XFormersImpl.__init__() got an unexpected keyword argument 'use_sqrt_alibi'")` |

## Local activation INT8 codec cost

| seq_len | bf16_bytes | int8_bytes | quantize_ms | dequantize_ms |
|---:|---:|---:|---:|---:|
| 1 | 4096 | 2052 | 0.3934 | 0.1550 |
| 128 | 524288 | 262148 | 0.4315 | 0.1648 |
| 512 | 2097152 | 1048580 | 0.5472 | 0.2017 |
| 1024 | 4194304 | 2097156 | 0.7208 | 0.2511 |

## Cross-node transfer

| bytes | avg_ms | effective_Gbps |
|---:|---:|---:|
| 1310720 | 10.9429 | 0.9582 |
| 2621440 | 22.0676 | 0.9503 |
| 5242880 | 44.4823 | 0.9429 |
| 10485760 | 88.2955 | 0.9501 |
