"""Verify Parkour source identities, split isolation, first-frame provenance and every latent."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from precompute_wan_magpie import atomic_save, identity
from wancond.magpie_data import WanCondData, cache_splits
from wancond.parkour_data import (DATASET, REFERENCE_TYPE, DEFAULT_PARKOUR, cache_entry,
                                 load_rows, validate_cached_clip)
from wancond.paths import DEFAULT_CHECKPOINT, check_checkpoint


def verify(root, metadata, checkpoint, allow_subset=False, output=None):
    root = Path(root)
    rows = load_rows(metadata)
    source = {row['key']: row for row in rows}
    manifest = json.loads((root / 'cache_manifest.json').read_text())
    config, entries = manifest['config'], manifest['clips']
    if (config['dataset'] != DATASET or config['reference_type'] != REFERENCE_TYPE
            or config['frames'] != 81 or config['fps'] != 16 or not config['first_frame_condition']
            or config['ref_size'] != config['size']):
        raise ValueError('Unexpected Parkour conditioning/preprocessing configuration')
    checkpoint = check_checkpoint(checkpoint, ('vae', 'text'))
    if config['vae_identity'] != identity(checkpoint / 'Wan2.2_VAE.pth'):
        raise ValueError('VAE checkpoint changed')
    table = torch.load(root / 'text_table.pt', map_location='cpu', weights_only=True)
    if table['model_identity'] != identity(checkpoint / 'models_t5_umt5-xxl-enc-bf16.pth'):
        raise ValueError('Text checkpoint changed')
    negative = table['emb']['']
    if negative.shape != (512, 4096) or not torch.isfinite(negative).all():
        raise ValueError('Invalid negative text embedding')
    keys = {entry['key'] for entry in entries}
    if (len(keys) != len(entries) or not keys <= source.keys()
            or not allow_subset and keys != source.keys()):
        raise ValueError('Cache does not cover the complete manifest (subsets require --allow-subset)')
    for entry in entries:
        if entry != cache_entry(source[entry['key']], config):
            raise ValueError(f'Source or cache identity changed: {entry["file"]}')
        validate_cached_clip(torch.load(root / entry['file'], map_location='cpu', weights_only=True), entry, config)
    train, val = cache_splits(root)
    dataset = WanCondData(root, train + val)
    # Exercise the shared training loader as well as Parkour-specific metadata checks.
    dataset[0]
    dataset[len(train)]
    summary = dict(status='passed', dataset=DATASET, reference_type=REFERENCE_TYPE,
                   conditioning=['whitebox_video', 'clip_first_rgb', 'prompt'],
                   clips=len(entries), counts=dict(Counter(e['split'] for e in entries)),
                   full_dataset=keys == source.keys(), every_latent_checked=True,
                   cache=str(root.resolve()), metadata=str(Path(metadata).resolve()))
    atomic_save(summary, output or root / 'verification_summary.json')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_PARKOUR / 'wancond_parkour_cache')
    parser.add_argument('--metadata', type=Path, default=DEFAULT_PARKOUR / 'wancond_parkour_metadata/metadata_all.jsonl')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--allow-subset', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(verify(args.data, args.metadata, args.checkpoint, args.allow_subset, args.out), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
