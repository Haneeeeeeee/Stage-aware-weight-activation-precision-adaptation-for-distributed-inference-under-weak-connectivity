import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path('/root/experiment/results')
RUNS = [
    ('Qwen2.5-3B BF16', ROOT/'phase_qwen3b_bf16_result.json'),
    ('Qwen2.5-7B BF16', ROOT/'phase_qwen7b_bf16_result.json'),
    ('Qwen2.5-14B BF16 len1024', ROOT/'phase_qwen14b_bf16_len1024_result.json'),
    ('Qwen2.5-3B GPTQ-Int4', ROOT/'phase_qwen3b_gptq_int4_result.json'),
]
FAILURES = [
    ROOT/'phase_qwen14b_bf16_result.json',
    ROOT/'smoke_qwen3b_g32int4_result.json',
    ROOT/'smoke_qwen3b_kv_fp8_result.json',
    ROOT/'smoke_qwen3b_kv_fp8_e4m3_result.json',
    ROOT/'smoke_qwen3b_kv_fp8_e5m2_result.json',
]

def load(p):
    return json.loads(p.read_text())

def summarize_rows(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['requested_prompt_tokens'], r['requested_output_tokens'])].append(r)
    out = []
    for (p, o), vals in sorted(groups.items()):
        out.append({
            'requested_prompt_tokens': p,
            'requested_output_tokens': o,
            'prompt_tokens_mean': mean(v['prompt_tokens'] for v in vals),
            'output_tokens_mean': mean(v['output_tokens'] for v in vals),
            'prefill_s_mean': mean(v['prefill_time'] for v in vals),
            'decode_s_mean': mean(v['decode_time'] for v in vals),
            'wall_s_mean': mean(v['wall_time'] for v in vals),
            'decode_tps_mean': mean(v['decode_tokens_per_second'] for v in vals),
        })
    return out

summary = {'runs': {}, 'failures': [], 'transfer': None, 'local_activation_codec': None}
for name, path in RUNS:
    if path.exists():
        obj = load(path)
        summary['runs'][name] = {
            'status': obj['status'],
            'load_seconds': obj.get('load_seconds'),
            'engine_args': obj.get('engine_args', {}),
            'table': summarize_rows(obj.get('rows', [])),
        }
for path in FAILURES:
    if path.exists():
        obj = load(path)
        summary['failures'].append({
            'label': obj.get('label'),
            'model': obj.get('model'),
            'status': obj.get('status'),
            'error': obj.get('error'),
        })
transfer_path = ROOT/'transfer_rank0.json'
if transfer_path.exists():
    summary['transfer'] = load(transfer_path)
codec_path = ROOT/'local_activation_codec.json'
if codec_path.exists():
    summary['local_activation_codec'] = load(codec_path)

(ROOT/'experiment_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))

lines = []
lines.append('# Experiment Summary')
lines.append('')
lines.append('## Phase-map averages')
for name, data in summary['runs'].items():
    lines.append('')
    lines.append(f'### {name}')
    lines.append('')
    lines.append('| req_prompt | req_output | prompt_mean | prefill_s | decode_s | wall_s | decode_tok/s |')
    lines.append('|---:|---:|---:|---:|---:|---:|---:|')
    for row in data['table']:
        lines.append(
            f"| {row['requested_prompt_tokens']} | {row['requested_output_tokens']} | "
            f"{row['prompt_tokens_mean']:.1f} | {row['prefill_s_mean']:.4f} | "
            f"{row['decode_s_mean']:.4f} | {row['wall_s_mean']:.4f} | {row['decode_tps_mean']:.2f} |"
        )
lines.append('')
lines.append('## Feasibility / failure cases')
lines.append('')
lines.append('| label | status | error |')
lines.append('|---|---|---|')
for item in summary['failures']:
    err = (item['error'] or '').replace('|', '\\|')
    lines.append(f"| {item['label']} | {item['status']} | `{err}` |")
lines.append('')
lines.append('## Local activation INT8 codec cost')
lines.append('')
if summary['local_activation_codec']:
    lines.append('| seq_len | bf16_bytes | int8_bytes | quantize_ms | dequantize_ms |')
    lines.append('|---:|---:|---:|---:|---:|')
    for row in summary['local_activation_codec']['rows']:
        lines.append(f"| {row['seq_len']} | {row['bf16_payload_bytes']} | {row['int8_payload_bytes']} | {row['quantize_ms_avg']:.4f} | {row['dequantize_ms_avg']:.4f} |")
else:
    lines.append('No local activation codec result found.')
lines.append('')
lines.append('## Cross-node transfer')
lines.append('')
if summary['transfer']:
    tx = summary['transfer']
    rows = tx['rows'] if isinstance(tx, dict) and 'rows' in tx else tx
    lines.append('| bytes | avg_ms | effective_Gbps |')
    lines.append('|---:|---:|---:|')
    for row in rows:
        lines.append(f"| {row['bytes']} | {row['avg_ms']:.4f} | {row.get('effective_gbps', row.get('gbps_effective')):.4f} |")
else:
    lines.append('No transfer result found.')

(ROOT/'experiment_summary.md').write_text('\n'.join(lines) + '\n')
print(ROOT/'experiment_summary.md')
