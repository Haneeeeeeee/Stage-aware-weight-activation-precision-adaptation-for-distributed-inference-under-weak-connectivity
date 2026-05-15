import importlib.util
import json
import os
import socket
from pathlib import Path
import torch

mods = ['transformers','accelerate','vllm','bitsandbytes','auto_gptq','optimum']
root = Path('/mnt/data/models')
info = {
    'hostname': socket.gethostname(),
    'torch_version': torch.__version__,
    'cuda_available': torch.cuda.is_available(),
    'device_count': torch.cuda.device_count(),
    'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    'device_memory_bytes': torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
    'modules': {m: bool(importlib.util.find_spec(m)) for m in mods},
    'models': sorted([p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith('.')]),
}
print(json.dumps(info, ensure_ascii=False, indent=2))