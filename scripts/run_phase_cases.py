import argparse
import asyncio
import json
import os
import sys
import time
import traceback
from pathlib import Path


def build_prompt(tokenizer, target_tokens: int) -> str:
    seed = '请简要解释分布式推理中的通信、计算与缓存权衡。'
    text = seed
    while len(tokenizer.encode(text, add_special_tokens=False)) < target_tokens:
        text += seed
    ids = tokenizer.encode(text, add_special_tokens=False)[:target_tokens]
    body = tokenizer.decode(ids, skip_special_tokens=True)
    return tokenizer.apply_chat_template(
        [{'role': 'user', 'content': body}], tokenize=False, add_generation_prompt=True
    )


async def run_one(engine, prompt, max_tokens, request_id):
    from vllm import SamplingParams
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    final_output = None
    first_token_time = None
    t0 = time.perf_counter()
    async for out in engine.generate(prompt, sampling_params, request_id):
        final_output = out
        if first_token_time is None and out.outputs and out.outputs[0].token_ids:
            first_token_time = time.perf_counter()
    t1 = time.perf_counter()
    prompt_tokens = len(final_output.prompt_token_ids or []) if final_output else 0
    output_tokens = len(final_output.outputs[0].token_ids) if final_output and final_output.outputs else 0
    return {
        'prompt_tokens': prompt_tokens,
        'output_tokens': output_tokens,
        'prefill_time': (first_token_time or t1) - t0,
        'decode_time': max(t1 - (first_token_time or t1), 0.0),
        'wall_time': t1 - t0,
        'decode_tokens_per_second': output_tokens / max(t1 - (first_token_time or t1), 1e-9),
    }


async def amain(args):
    os.environ.setdefault('IXFORMER_SKIP_INIT_COMM_WITH_STORE', '1')
    os.environ.setdefault('GLOO_SOCKET_IFNAME', 'enp18s0')
    os.environ.setdefault('NCCL_SOCKET_IFNAME', 'enp18s0')
    os.environ.setdefault('NCCL_DEBUG', 'INFO')
    os.environ.setdefault('VLLM_USE_RAY_COMPILED_DAG', '0')
    os.environ.setdefault('VLLM_USE_RAY_COMPILED_DAG_NCCL_CHANNEL', '0')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f'{args.label}_result.json'
    rows_path = out_dir / f'{args.label}_rows.jsonl'
    result = {
        'status': 'started',
        'label': args.label,
        'started_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'model': args.model,
        'env': {k: os.environ.get(k) for k in [
            'IXFORMER_SKIP_INIT_COMM_WITH_STORE',
            'GLOO_SOCKET_IFNAME',
            'NCCL_SOCKET_IFNAME',
            'NCCL_DEBUG',
            'VLLM_USE_RAY_COMPILED_DAG',
            'VLLM_USE_RAY_COMPILED_DAG_NCCL_CHANNEL',
        ]},
        'rows': [],
    }
    try:
        from transformers import AutoTokenizer
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.engine.async_llm_engine import AsyncLLMEngine

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        engine_kwargs = dict(
            model=args.model,
            trust_remote_code=True,
            dtype=args.dtype,
            kv_cache_dtype=args.kv_cache_dtype,
            quantization=args.quantization,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            pipeline_parallel_size=args.pp,
            tensor_parallel_size=args.tp,
        )
        if args.pp > 1 or args.tp > 1:
            engine_kwargs['distributed_executor_backend'] = 'ray'
        engine_args = AsyncEngineArgs(**engine_kwargs)
        result['engine_args'] = {
            'model': args.model,
            'dtype': args.dtype,
            'kv_cache_dtype': args.kv_cache_dtype,
            'quantization': args.quantization,
            'max_model_len': args.max_model_len,
            'gpu_memory_utilization': args.gpu_memory_utilization,
            'pipeline_parallel_size': args.pp,
            'tensor_parallel_size': args.tp,
        }
        t0 = time.perf_counter()
        engine = AsyncLLMEngine.from_engine_args(engine_args)
        result['load_seconds'] = time.perf_counter() - t0

        prompt_lengths = [int(x) for x in args.prompt_lengths.split(',') if x]
        output_lengths = [int(x) for x in args.output_lengths.split(',') if x]

        warm_prompt = build_prompt(tokenizer, min(prompt_lengths))
        for i in range(args.warmup):
            await run_one(engine, warm_prompt, min(output_lengths), f'{args.label}-warmup-{i}')

        with rows_path.open('w', encoding='utf-8') as f:
            idx = 0
            for prompt_len in prompt_lengths:
                prompt = build_prompt(tokenizer, prompt_len)
                for output_len in output_lengths:
                    for rep in range(args.repeats):
                        idx += 1
                        metrics = await run_one(engine, prompt, output_len, f'{args.label}-{idx}')
                        row = {
                            'requested_prompt_tokens': prompt_len,
                            'requested_output_tokens': output_len,
                            'repeat': rep,
                            **metrics,
                        }
                        result['rows'].append(row)
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
                        f.flush()
                        print(json.dumps(row, ensure_ascii=False), flush=True)
        result['status'] = 'ok'
    except Exception as exc:
        result.update({'status': 'failed', 'error': repr(exc), 'traceback': traceback.format_exc()})
    finally:
        result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
        print(json.dumps(result, indent=2, ensure_ascii=False))
        code = 0 if result.get('status') == 'ok' else 2
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out-dir', default='/root/experiment/results')
    parser.add_argument('--dtype', default='bfloat16')
    parser.add_argument('--kv-cache-dtype', default='auto')
    parser.add_argument('--quantization', default=None)
    parser.add_argument('--pp', type=int, default=2)
    parser.add_argument('--tp', type=int, default=1)
    parser.add_argument('--max-model-len', type=int, default=128)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.2)
    parser.add_argument('--prompt-lengths', default='32,64')
    parser.add_argument('--output-lengths', default='16')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=1)
    args = parser.parse_args()
    asyncio.run(amain(args))

if __name__ == '__main__':
    main()