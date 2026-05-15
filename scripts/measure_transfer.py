import argparse
import json
import time
import torch
import torch.distributed as dist


def quantize(x, bits):
    if bits == 16:
        return x
    qmax = (1 << (bits - 1)) - 1
    scale = x.abs().amax().clamp_min(1e-6) / qmax
    q = torch.clamp((x / scale).round(), -qmax - 1, qmax).to(torch.int8)
    return q, scale


def dequantize(payload, bits):
    if bits == 16:
        return payload
    q, scale = payload
    return q.float() * scale


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rank', type=int, required=True)
    p.add_argument('--world-size', type=int, default=2)
    p.add_argument('--master-addr', type=str, required=True)
    p.add_argument('--master-port', type=str, default='29500')
    p.add_argument('--hidden-size', type=int, default=5120)
    p.add_argument('--seq-len', type=int, default=2048)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--bits', type=int, choices=[16,8,4], default=16)
    p.add_argument('--iters', type=int, default=30)
    args = p.parse_args()

    dist.init_process_group(
        backend='nccl',
        init_method=f'tcp://{args.master_addr}:{args.master_port}',
        rank=args.rank,
        world_size=args.world_size,
    )
    torch.cuda.set_device(0)
    shape = (args.batch_size, args.seq_len, args.hidden_size)
    x = torch.randn(shape, device='cuda', dtype=torch.float16)
    torch.cuda.synchronize()

    # warmup
    for _ in range(5):
        if args.bits == 16:
            if args.rank == 0:
                dist.send(x, dst=1)
            else:
                dist.recv(x, src=0)
        else:
            q, scale = quantize(x, args.bits)
            if args.rank == 0:
                dist.send(q, dst=1)
                dist.send(scale, dst=1)
            else:
                dist.recv(q, src=0)
                dist.recv(scale, src=0)
                _ = dequantize((q, scale), args.bits)
    torch.cuda.synchronize()

    latencies = []
    for _ in range(args.iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if args.bits == 16:
            if args.rank == 0:
                dist.send(x, dst=1)
            else:
                dist.recv(x, src=0)
        else:
            q, scale = quantize(x, args.bits)
            if args.rank == 0:
                dist.send(q, dst=1)
                dist.send(scale, dst=1)
            else:
                dist.recv(q, src=0)
                dist.recv(scale, src=0)
                _ = dequantize((q, scale), args.bits)
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)

    if args.rank == 0:
        print(json.dumps({
            'shape': shape,
            'bits': args.bits,
            'iters': args.iters,
            'avg_ms': sum(latencies) / len(latencies),
            'min_ms': min(latencies),
            'max_ms': max(latencies),
        }))
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
