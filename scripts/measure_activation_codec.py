import argparse
import json
import time
import torch
import torch.distributed as dist


def quantize_int8(x: torch.Tensor):
    scale = x.abs().amax().clamp_min(1e-6) / 127.0
    q = torch.clamp((x / scale).round(), -127, 127).to(torch.int8)
    return q, scale


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rank', type=int, required=True)
    p.add_argument('--master-addr', required=True)
    p.add_argument('--master-port', default='29521')
    p.add_argument('--seq-lens', default='1,128,512,1024')
    p.add_argument('--hidden-size', type=int, default=2048)
    p.add_argument('--iters', type=int, default=20)
    p.add_argument('--warmup', type=int, default=5)
    args = p.parse_args()

    torch.cuda.set_device(0)
    dist.init_process_group(
        backend='nccl',
        init_method=f'tcp://{args.master_addr}:{args.master_port}',
        rank=args.rank,
        world_size=2,
    )

    ack = torch.empty(1, dtype=torch.uint8, device='cuda')
    rows = []
    for seq_len in [int(x) for x in args.seq_lens.split(',') if x]:
        shape = (seq_len, args.hidden_size)
        bf16_send = torch.randn(shape, dtype=torch.bfloat16, device='cuda') if args.rank == 0 else None
        bf16_recv = torch.empty(shape, dtype=torch.bfloat16, device='cuda') if args.rank == 1 else None
        int8_send = torch.empty(shape, dtype=torch.int8, device='cuda') if args.rank == 0 else None
        int8_recv = torch.empty(shape, dtype=torch.int8, device='cuda') if args.rank == 1 else None
        scale_send = torch.empty(1, dtype=torch.float32, device='cuda') if args.rank == 0 else None
        scale_recv = torch.empty(1, dtype=torch.float32, device='cuda') if args.rank == 1 else None

        # BF16 end-to-end baseline: send -> recv -> ack
        for _ in range(args.warmup):
            if args.rank == 0:
                dist.send(bf16_send, dst=1)
                dist.recv(ack, src=1)
            else:
                dist.recv(bf16_recv, src=0)
                dist.send(ack, dst=0)
        torch.cuda.synchronize()
        bf16_vals = []
        for _ in range(args.iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if args.rank == 0:
                dist.send(bf16_send, dst=1)
                dist.recv(ack, src=1)
            else:
                dist.recv(bf16_recv, src=0)
                dist.send(ack, dst=0)
            torch.cuda.synchronize()
            bf16_vals.append((time.perf_counter() - t0) * 1000)

        # INT8 codec: quantize -> send scale + tensor -> dequantize -> ack
        for _ in range(args.warmup):
            if args.rank == 0:
                q, s = quantize_int8(bf16_send)
                int8_send.copy_(q)
                scale_send.copy_(s)
                dist.send(scale_send, dst=1)
                dist.send(int8_send, dst=1)
                dist.recv(ack, src=1)
            else:
                dist.recv(scale_recv, src=0)
                dist.recv(int8_recv, src=0)
                _ = int8_recv.to(torch.float32) * scale_recv
                dist.send(ack, dst=0)
        torch.cuda.synchronize()
        int8_vals = []
        q_vals = []
        for _ in range(args.iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if args.rank == 0:
                q0 = time.perf_counter()
                q, s = quantize_int8(bf16_send)
                int8_send.copy_(q)
                scale_send.copy_(s)
                torch.cuda.synchronize()
                q_vals.append((time.perf_counter() - q0) * 1000)
                dist.send(scale_send, dst=1)
                dist.send(int8_send, dst=1)
                dist.recv(ack, src=1)
            else:
                dist.recv(scale_recv, src=0)
                dist.recv(int8_recv, src=0)
                _ = int8_recv.to(torch.float32) * scale_recv
                dist.send(ack, dst=0)
            torch.cuda.synchronize()
            int8_vals.append((time.perf_counter() - t0) * 1000)

        if args.rank == 0:
            rows.append({
                'seq_len': seq_len,
                'hidden_size': args.hidden_size,
                'bf16_payload_bytes': seq_len * args.hidden_size * 2,
                'int8_payload_bytes': seq_len * args.hidden_size + 4,
                'bf16_roundtrip_ms_avg': sum(bf16_vals) / len(bf16_vals),
                'int8_codec_roundtrip_ms_avg': sum(int8_vals) / len(int8_vals),
                'int8_quantize_ms_avg': sum(q_vals) / len(q_vals),
                'speedup_vs_bf16': (sum(bf16_vals) / len(bf16_vals)) / (sum(int8_vals) / len(int8_vals)),
            })

    if args.rank == 0:
        print(json.dumps({'rows': rows}, ensure_ascii=False, indent=2))
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
