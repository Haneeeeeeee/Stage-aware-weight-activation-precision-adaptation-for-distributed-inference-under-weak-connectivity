import json
import time
import torch

rows = []
for seq_len in [1, 128, 512, 1024]:
    x = torch.randn((seq_len, 2048), dtype=torch.bfloat16, device='cuda')
    # warmup
    for _ in range(10):
        scale = x.abs().amax().clamp_min(1e-6) / 127.0
        q = torch.clamp((x / scale).round(), -127, 127).to(torch.int8)
        y = q.to(torch.float32) * scale
    torch.cuda.synchronize()
    q_vals, dq_vals = [], []
    for _ in range(50):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        scale = x.abs().amax().clamp_min(1e-6) / 127.0
        q = torch.clamp((x / scale).round(), -127, 127).to(torch.int8)
        torch.cuda.synchronize()
        q_vals.append((time.perf_counter() - t0) * 1000)
        t1 = time.perf_counter()
        y = q.to(torch.float32) * scale
        torch.cuda.synchronize()
        dq_vals.append((time.perf_counter() - t1) * 1000)
    rows.append({
        'seq_len': seq_len,
        'hidden_size': 2048,
        'bf16_payload_bytes': seq_len * 2048 * 2,
        'int8_payload_bytes': seq_len * 2048 + 4,
        'quantize_ms_avg': sum(q_vals) / len(q_vals),
        'dequantize_ms_avg': sum(dq_vals) / len(dq_vals),
    })
print(json.dumps({'rows': rows}, indent=2))
