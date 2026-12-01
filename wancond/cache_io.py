"""Shared cache writes, source identities, split selection and text encoding."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

import torch


def atomic_save(value, path, tensor=False):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    os.close(fd)
    try:
        if tensor:
            torch.save(value, temporary)
        else:
            Path(temporary).write_text(json.dumps(value, ensure_ascii=False, indent=2))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)

def select_rows(rows, train_limit=0, val_limit=0):
    groups = {s: [r for r in rows if r['split'] == s] for s in ('train', 'val')}
    for group in groups.values():
        random.Random(0).shuffle(group)
    selected = (groups['train'][:train_limit] if train_limit else groups['train']) + (groups['val'][:val_limit] if val_limit else groups['val'])
    if not selected:
        raise ValueError('No samples selected')
    return selected

def encode_text(rows, out, checkpoint, device):
    from wanvendor.t5 import T5EncoderModel
    model_identity = identity(checkpoint / 'models_t5_umt5-xxl-enc-bf16.pth')
    with (out / '.text_table.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        emb = {}
        if (out / 'text_table.pt').exists():
            previous = torch.load(out / 'text_table.pt', map_location='cpu', weights_only=True)
            if previous.get('model_identity') != model_identity:
                raise ValueError('Existing text table belongs to another model; use a fresh output directory')
            emb = previous['emb']
        missing = sorted(({r['prompt'] for r in rows} | {''}) - emb.keys())
        if missing:
            t5 = T5EncoderModel(text_len=512, dtype=torch.bfloat16, device=device,
                                checkpoint_path=str(checkpoint / 'models_t5_umt5-xxl-enc-bf16.pth'),
                                tokenizer_path=str(checkpoint / 'google/umt5-xxl'))
            for i, prompt in enumerate(missing):
                with torch.inference_mode():
                    e = t5([prompt], device)[0][:512].to(dtype=torch.bfloat16, device='cpu')
                if not torch.isfinite(e).all():
                    raise ValueError(f'Nonfinite text encoding: {prompt}')
                padded = torch.zeros(512, 4096, dtype=torch.bfloat16)
                padded[:len(e)] = e
                emb[prompt] = padded
                print(f'text {i + 1}/{len(missing)}', flush=True)
            atomic_save(dict(emb=emb, text_len=512, model_identity=model_identity), out / 'text_table.pt', True)
        atomic_save(dict(neg_emb=emb[''], prompt=''), out / 'neg_emb.pt', True)
    print(f'text done: {len(emb)} embeddings', flush=True)
