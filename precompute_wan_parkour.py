"""Encode Parkour tar clips; use only the first RGB frame as the global style image."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import torch

from precompute_wan_magpie import atomic_save, encode_text, identity, select_rows
from wancond.parkour_data import (DATASET, REFERENCE_TYPE, FrameReader, cache_entry,
                                 encode_clip, load_rows, validate_cached_clip)
from wancond.paths import DEFAULT_CHECKPOINT, check_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jsonl', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--size', default='832x480')
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world', type=int, default=1)
    parser.add_argument('--limit-train', type=int, default=0)
    parser.add_argument('--limit-val', type=int, default=0)
    parser.add_argument('--text', action='store_true')
    parser.add_argument('--vae-dtype', choices=('float32', 'bfloat16'), default='float32')
    args = parser.parse_args()
    width, height = map(int, args.size.split('x'))
    if (any(d <= 0 or d % 32 for d in (width, height)) or not 0 <= args.rank < args.world
            or min(args.limit_train, args.limit_val) < 0):
        parser.error('Require positive dimensions divisible by 32, valid rank/world and nonnegative limits')
    rows = load_rows(args.jsonl)
    args.out.mkdir(parents=True, exist_ok=True)
    # Keep independent launches off the same rank, including its progress/failure files.
    with (args.out / f'.rank{args.rank}.lock').open('w') as rank_lock:
        fcntl.flock(rank_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoint = check_checkpoint(args.checkpoint, ('text',) if args.text else ('vae',))
        if args.text:
            encode_text(rows, args.out, checkpoint, args.device)
            return
        rows = select_rows(rows, train_limit=args.limit_train, val_limit=args.limit_val)
        rows = sorted(rows, key=lambda r: (r['run'], r['start']))
        config = dict(schema=1, dataset=DATASET, reference_type=REFERENCE_TYPE,
                      frames=81, fps=16, size=[width, height], ref_size=[width, height],
                      resize='center_crop_bicubic', first_frame_condition=True,
                      vae_identity=identity(checkpoint / 'Wan2.2_VAE.pth'), vae_dtype=args.vae_dtype)
        entries = [cache_entry(row, config) for row in rows]
        manifest = dict(config=config, clips=entries)
        with (args.out / '.cache_manifest.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for name, value in (('cache_config.json', config), ('cache_manifest.json', manifest)):
                path = args.out / name
                if path.exists() and json.loads(path.read_text()) != value:
                    raise ValueError(f'Cache inputs/settings changed; use a fresh output directory: {path}')
            atomic_save(config, args.out / 'cache_config.json')
            atomic_save(manifest, args.out / 'cache_manifest.json')
        from wanvendor.vae2_2 import Wan2_2_VAE
        vae = None
        reader = FrameReader()
        encoded = reused = 0
        started = time.monotonic()
        assigned = list(zip(rows, entries))[args.rank::args.world]

        def progress():
            atomic_save(dict(rank=args.rank, encoded=encoded, reused=reused, total=len(assigned),
                             elapsed_seconds=time.monotonic() - started),
                        args.out / f'progress_rank{args.rank}.json')

        progress()
        try:
            for row, entry in assigned:
                destination = args.out / entry['file']
                try:
                    if destination.exists():
                        validate_cached_clip(torch.load(destination, map_location='cpu', weights_only=True), entry, config)
                        reused += 1
                    else:
                        if vae is None:
                            vae = Wan2_2_VAE(vae_pth=str(checkpoint / 'Wan2.2_VAE.pth'), device=args.device,
                                            dtype=getattr(torch, args.vae_dtype))
                        data = encode_clip(vae, reader, row, width, height, args.device)
                        data.update(cache_signature=entry['signature'], prompt=row['prompt'], video=row['video'],
                                    split=row['split'], scene=row['scene'], appearance=row['appearance'],
                                    dataset=DATASET, reference_type=REFERENCE_TYPE, reference_frame=row['start'],
                                    reference_image=f'{row["run"]}/frames-{row["start"] // 1600 * 1600:06d}.tar#{row["start"]:06d}.jpg')
                        validate_cached_clip(data, entry, config)
                        if cache_entry(row, config) != entry:
                            raise ValueError('Source changed during encoding')
                        atomic_save(data, destination, tensor=True)
                        encoded += 1
                    print(f'rank {args.rank}: {encoded + reused}/{len(assigned)} {entry["file"]}', flush=True)
                    progress()
                except BaseException as error:
                    atomic_save(dict(file=entry['file'], error=str(error)), args.out / f'failure_rank{args.rank}.json')
                    raise
        finally:
            reader.close()
        (args.out / f'failure_rank{args.rank}.json').unlink(missing_ok=True)
        atomic_save(dict(rank=args.rank, encoded=encoded, reused=reused, complete=True),
                    args.out / f'status_rank{args.rank}.json')


if __name__ == '__main__':
    main()
