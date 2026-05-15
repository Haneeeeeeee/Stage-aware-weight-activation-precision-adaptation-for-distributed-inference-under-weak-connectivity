import argparse
import json
import time
import torch
import torch.distributed as dist


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rank', type=int, required=True)
    p.add_argument('--master-addr', required=True)
    p.add_argument('--master-port', default='29511')
    p.add_argument('--sizes', default='1310720,5242880,10485760')
    p.add_argument('--iters', type=int, default=20)
    args = p.parse_args()

    dist.init_process_group(
        backend='nccl',
        init_method=f'tcp://{args.master_addr}:{args.master_port}',
        rank=args.rank,
        world_size=2,
    )
    torch.cuda.set_device(0)
    results = []
    for nbytes in [int(x) for x in args.sizes.split(',') if x]:
        x = torch.empty(nbytes, dtype=torch.uint8, device='cuda')
        for _ in range(5):
            if args.rank == 0:
                dist.send(x, dst=1)
            else:
                dist.recv(x, src=0)
        torch.cuda.synchronize()
        vals = []
        for _ in range(args.iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if args.rank == 0:
                dist.send(x, dst=1)
            else:
                dist.recv(x, src=0)
            torch.cuda.synchronize()
            vals.append((time.perf_counter() - t0) * 1000)
        if args.rank == 0:
            results.append({
                'bytes': nbytes,
                'avg_ms': sum(vals) / len(vals),
                'min_ms': min(vals),
                'max_ms': max(vals),
                'gbps_effective': (nbytes * 8 / 1e9) / ((sum(vals) / len(vals)) / 1000),
            })
    if args.rank == 0:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    dist.destroy_process_group()

if __name__ == '__main__':
    main()