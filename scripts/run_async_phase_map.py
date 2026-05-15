import argparse
import asyncio
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

from transformers import AutoTokenizer


def build_prompt(tokenizer, target_tokens: int) -> str:
    seed = '请简要解释分布式推理中的通信、计算与缓存权衡。'
    text = seed
    while len(tokenizer.encode(text, add_special_tokens=False)) < target_tokens:
        text += seed
    ids = tokenizer.encode(text, add_special_tokens=False)[:target_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True)


def usage_from_output(output: Any) -> Dict[str, int]:
    prompt_tokens = len(output.prompt_token_ids or []) if output is not None else 0
    completion_tokens = len(output.outputs[0].token_ids) if output is not None and output.outputs else 0
    return {
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
        'total_tokens': prompt_tokens + completion_tokens,
    }


async def generate_one(engine, prompt: str, output_len: int, request_id: str) -> Dict[str, Any]:
    from vllm import SamplingParams
    sampling = SamplingParams(temperature=0.0, max_tokens=output_len)
    t0 = time.perf_counter()
    first_token_time = None
    final = None
    async for out in engine.generate(prompt, sampling, request_id):
        final = out
        if first_token_time is None and out.outputs and out.outputs[0].token_ids:
            first_token_time = time.perf_counter()
    t1 = time.perf_counter()
    usage = usage_from_output(final)
    return {
        'wall_time': t1 - t0,
        'prefill_time': (first_token_time or t1) - t0,
        'decode_time': max(t1 - (first_token_time or t1), 0.0),
        'decode_tokens': usage['completion_tokens'],
        'decode_tokens_per_second': (usage['completion_tokens'] / max(t1 - (first_token_time or t1), 1e-9)),
        'usage': usage,
    }


async def main_async(args):
    os.environ.setdefault('IXFORMER_SKIP_INIT_COMM_WITH_STORE', '1')
    os.environ.setdefault('GLOO_SOCKET_IFNAME', 'enp18s0')
    os.environ.setdefault('NCCL_SOCKET_IFNAME', 'enp18s0')
    os.environ.setdefault('VLLM_USE_RAY_COMPILED_DAG', '0')
    os.environ.setdefault('VLLM_USE_RAY_COMPILED_DAG_NCCL_CHANNEL', '0')

    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt_lengths = [int(x) for x in args.prompt_lengths.split(',') if x]
    output_lengths = [int(x) for x in args.output_lengths.split(',') if x]

    meta = {
        'label': args.label,
        'model': args.model,
        'dtype': args.dtype,
        'kv_cache_dtype': args.kv_cache_dtype,
        'quantization': args.quantization,
        'pp': args.pp,
        'tp': args.tp,
        'max_model_len': args.max_model_len,
        'gpu_memory_utilization': args.gpu_memory_utilization,
        'prompt_lengths': prompt_lengths,
        'output_lengths': output_lengths,
        'repeats': args.repeats,
        'warmup': args.warmup,
        'started_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    engine_args = AsyncEngineArgs(
        model=args.model,
        trust_remote_code=True,
        dtype=args.dtype,
        kv_cache_dtype=args.kv_cache_dtype,
        quantization=args.quantization,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        distributed_executor_backend='ray',
        pipeline_parallel_size=args.pp,
        tensor_parallel_size=args.tp,
    )

    result = {'meta': meta, 'rows': [], 'status': 'started'}
    t_load0 = time.perf_counter()
    try:
        engine = AsyncLLMEngine.from_engine_args(engine_args)
        load_seconds = time.perf_counter() - t_load0
        result['meta']['load_seconds'] = load_seconds

        warm_prompt = build_prompt(tokenizer, min(prompt_lengths))
        for i in range(args.warmup):
            await generate_one(engine, warm_prompt, min(output_lengths), f'warmup-{i}')

        request_idx = 0
        with out_path.open('w', encoding='utf-8') as f:
            for prompt_len in prompt_lengths:
                prompt = build_prompt(tokenizer, prompt_len)
                for output_len in output_lengths:
                    for repeat in range(args.repeats):
                        request_idx += 1
                        metrics = await generate_one(engine, prompt, output_len, f'{args.label}-{request_idx}')
                        row = {
                            'label': args.label,
                            'model': args.model,
                            'requested_prompt_tokens': prompt_len,
                            'requested_output_tokens': output_len,
                            'repeat': repeat,
                            **metrics,
                        }
                        result['rows'].append(row)
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
                        f.flush()
                        print(json.dumps(row, ensure_ascii=False), flush=True)
        result['status'] = 'ok'
    except Exception as exc:
        result['status'] = 'failed'
        result['error'] = repr(exc)
        result['traceback'] = traceback.format_exc()
        raise
    finally:
        summary_path = out_path.with_suffix('.summary.json')
        summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--label', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--dtype', default='bfloat16')
    p.add_argument('--kv-cache-dtype', default='auto')
    p.add_argument('--quantization', default=None)
    p.add_argument('--pp', type=int, default=2)
    p.add_argument('--tp', type=int, default=1)
    p.add_argument('--max-model-len', type=int, default=2048)
    p.add_argument('--gpu-memory-utilization', type=float, default=0.85)
    p.add_argument('--prompt-lengths', default='128,512,1024,2048')
    p.add_argument('--output-lengths', default='32,128')
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--warmup', type=int, default=1)
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == '__main__':
    main()