import argparse
import json
import time
import urllib.request
from pathlib import Path
from transformers import AutoTokenizer


def build_prompt(tokenizer, target_tokens: int) -> str:
    seed = '请简要解释分布式推理中的通信与计算权衡。'
    text = seed
    while len(tokenizer.encode(text, add_special_tokens=False)) < target_tokens:
        text += seed
    ids = tokenizer.encode(text, add_special_tokens=False)[:target_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True)


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return json.loads(resp.read().decode('utf-8'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', default='http://127.0.0.1:8000/v1/chat/completions')
    p.add_argument('--model-path', default='/mnt/data/models/Qwen2.5-3B-Instruct')
    p.add_argument('--model-name', default='Qwen2.5-3B-Instruct')
    p.add_argument('--prompt-lengths', default='128,512,1024')
    p.add_argument('--output-lengths', default='32,128')
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--out', default='/root/experiment/results/pp_baseline.jsonl')
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    prompt_lengths = [int(x) for x in args.prompt_lengths.split(',') if x]
    output_lengths = [int(x) for x in args.output_lengths.split(',') if x]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    warmup_prompt = build_prompt(tokenizer, min(prompt_lengths))
    for _ in range(args.warmup):
        post_json(args.server, {
            'model': args.model_name,
            'messages': [{'role': 'user', 'content': warmup_prompt}],
            'stream': False,
            'temperature': 0.0,
            'max_tokens': min(output_lengths),
        })

    with out_path.open('w', encoding='utf-8') as f:
        for prompt_len in prompt_lengths:
            prompt = build_prompt(tokenizer, prompt_len)
            for output_len in output_lengths:
                for repeat in range(args.repeats):
                    payload = {
                        'model': args.model_name,
                        'messages': [{'role': 'user', 'content': prompt}],
                        'stream': False,
                        'temperature': 0.0,
                        'max_tokens': output_len,
                    }
                    t0 = time.perf_counter()
                    resp = post_json(args.server, payload)
                    wall = time.perf_counter() - t0
                    row = {
                        'model': args.model_name,
                        'requested_prompt_tokens': prompt_len,
                        'requested_output_tokens': output_len,
                        'repeat': repeat,
                        'wall_time': wall,
                        'usage': resp.get('usage', {}),
                        'metrics': resp.get('metrics', {}),
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    f.flush()
                    print(json.dumps(row, ensure_ascii=False))

if __name__ == '__main__':
    main()