"""Validated Magpie caches, with the source train/validation split preserved."""
import json
from pathlib import Path
import torch


def cache_splits(root):
    root = Path(root)
    entries = json.loads((root / 'cache_manifest.json').read_text())['clips']
    splits = {'train': [], 'val': []}
    seen = set()
    for entry in entries:
        file = root / entry['file']
        if entry['file'] in seen:
            raise ValueError(f'Duplicate cache: {file}')
        seen.add(entry['file'])
        if not file.is_file():
            raise FileNotFoundError(f'Incomplete precompute: {file}')
        splits[entry['split']].append(str(file))
    if not all(splits.values()):
        raise ValueError('Both source train and validation caches are required')
    return splits['train'], splits['val']


class WanCondData(torch.utils.data.Dataset):
    def __init__(self, root, files):
        root = Path(root)
        self.files = files
        table = torch.load(root / 'text_table.pt', map_location='cpu', weights_only=True)
        self.emb, self.L = table['emb'], table['text_len']
        if self.L != 512:
            raise ValueError('Expected 512 text tokens')
        self.entries = {e['file']: e for e in json.loads((root / 'cache_manifest.json').read_text())['clips']}
        # Many clips share a scene caption; validate its 4 MiB embedding just once.
        for prompt in {self.entries[Path(file).name]['prompt'] for file in files}:
            e = self.emb[prompt]
            if e.ndim != 2 or e.shape[1] != 4096 or e.shape[0] > self.L or not torch.isfinite(e).all():
                raise ValueError(f'Invalid text embedding: {prompt}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        file = self.files[i]
        d = torch.load(file, map_location='cpu', weights_only=True)
        expected = self.entries[Path(file).name]
        if d.get('cache_signature') != expected['signature'] or d['prompt'] != expected['prompt'] or d.get('split') != expected['split'] or d.get('video') != expected['video']:
            raise ValueError(f'Stale cache: {file}; rerun precompute')
        x, c, r = d['latent'], d['cond'], d['ref_latent']
        if x.ndim != 4 or x.shape[0] != 48 or c.shape != x.shape or any(s % 2 for s in x.shape[-2:]):
            raise ValueError(f'Invalid video latents: {file}')
        if r.ndim != 4 or tuple(r.shape[:2]) != (48, 1) or any(s % 2 for s in r.shape[-2:]):
            raise ValueError(f'Invalid reference latent: {file}')
        if not all(torch.isfinite(t).all() for t in (x, c, r)):
            raise ValueError(f'Nonfinite latent: {file}')
        e = self.emb[d['prompt']]
        if e.shape[0] < self.L:
            e = torch.cat([e, e.new_zeros(self.L - e.shape[0], e.shape[1])])
        return dict(latent=x, cond=c, context=e, ref_lat=r)


def collate(batch):
    out = {k: torch.stack([x[k] for x in batch]) for k in ('latent', 'cond', 'context')}
    out['ref_lat'] = torch.stack([x['ref_lat'] for x in batch])[:, None]
    b, _, f, h, w = out['latent'].shape
    # cover is indexed by DiT patches, not VAE pixels. Spatial patch size is 2x2.
    out['cover'] = torch.ones(b, f, h // 2, w // 2, 1, dtype=torch.bfloat16)
    out['ref_slots'] = torch.ones(b, 1, dtype=torch.long)
    return out
