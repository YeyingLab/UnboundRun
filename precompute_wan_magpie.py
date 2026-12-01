"""Encode a unified Magpie manifest; fail on bad inputs and preserve source splits."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time
import numpy as np
from PIL import Image, ImageOps
import torch
from wancond.paths import DEFAULT_CHECKPOINT, check_checkpoint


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


def read_video(path, frames, W, H):
    vf = f'scale={W}:{H}:force_original_aspect_ratio=increase:flags=bicubic,crop={W}:{H}'
    result = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-filter_threads', '1', '-i', str(path),
                             '-vf', vf, '-frames:v', str(frames), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True)
    if result.returncode or len(result.stdout) != frames * W * H * 3:
        raise ValueError(f'Cannot decode {frames} frames from {path}: {result.stderr.decode(errors="replace")}')
    v = np.frombuffer(result.stdout, np.uint8).reshape(frames, H, W, 3).copy()
    return torch.from_numpy(v).permute(3, 0, 1, 2).float().div(127.5).sub(1)


def read_image(path, W, H):
    with Image.open(path) as source:
        source = ImageOps.exif_transpose(source).convert('RGBA')
        white = Image.new('RGBA', source.size, 'white')
        white.alpha_composite(source)
        fitted = ImageOps.contain(white.convert('RGB'), (W, H), Image.Resampling.LANCZOS)
        canvas = Image.new('RGB', (W, H), 'white')
        canvas.paste(fitted, ((W - fitted.width) // 2, (H - fitted.height) // 2))
    return torch.from_numpy(np.asarray(canvas).copy()).permute(2, 0, 1)[:, None].float().div(127.5).sub(1)


def load_rows(jsonl, root):
    rows, seen, scene_prompts = [], set(), {}
    for line in Path(jsonl).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ('video', 'animate2_reference_video', 'animate2_reference_image'):
            row[key] = str((Path(root) / row[key]).resolve())
            if not Path(row[key]).is_file():
                raise FileNotFoundError(row[key])
        if row['video'] in seen or not row['prompt'].strip():
            raise ValueError(f'Duplicate video or empty prompt: {row["video"]}')
        scene = row.get('scene') or Path(row['video']).parent.parent.name
        if '人物外观' in row['prompt'] or scene in scene_prompts and scene_prompts[scene] != row['prompt']:
            raise ValueError(f'{scene}: require one scene-only prompt; run prepare_magpie.py first')
        scene_prompts[scene] = row['prompt']
        seen.add(row['video'])
        row.setdefault('split', Path(row['video']).parent.name)
        if row['split'] not in ('train', 'val'):
            raise ValueError(f'Unknown split: {row["split"]}')
        row.setdefault('key', fingerprint([row[k] for k in ('video', 'animate2_reference_video', 'animate2_reference_image', 'prompt')])[:24])
        rows.append(row)
    return rows


def select_rows(rows, train_limit=0, val_limit=0, limit=0):
    groups = {s: [r for r in rows if r['split'] == s] for s in ('train', 'val')}
    for group in groups.values():
        random.Random(0).shuffle(group)
    if limit:
        if limit < 2:
            raise ValueError('--limit needs at least 2 to preserve both splits')
        val_limit = max(1, limit // 5)
        train_limit = limit - val_limit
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for positional in ('jsonl', 'root', 'out'):
        ap.add_argument(positional)
    ap.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--rank', type=int, default=0)
    ap.add_argument('--world', type=int, default=1)
    ap.add_argument('--frames', type=int, default=81)
    ap.add_argument('--size', default='832x480')
    ap.add_argument('--ref-size', default='320x480')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--limit-train', type=int, default=0)
    ap.add_argument('--limit-val', type=int, default=0)
    ap.add_argument('--text', action='store_true')
    ap.add_argument('--rebuild', action='store_true')
    ap.add_argument('--vae-dtype', choices=('float32', 'bfloat16'), default='float32')
    a = ap.parse_args()
    W, H = map(int, a.size.split('x'))
    RW, RH = map(int, a.ref_size.split('x'))
    if min(a.limit, a.limit_train, a.limit_val) < 0 or not 0 <= a.rank < a.world or a.frames % 4 != 1 or a.frames < 5 or any(d <= 0 or d % 32 for d in (W, H, RW, RH)):
        ap.error('Require valid rank/world, frames=4k+1 (k>=1), and positive dimensions divisible by 32')
    rows = load_rows(a.jsonl, a.root)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = check_checkpoint(a.checkpoint, ('text',) if a.text else ('vae',))
    if a.text:
        encode_text(rows, out, checkpoint, a.device)
        return
    rows = select_rows(rows, a.limit_train, a.limit_val, a.limit)
    config = dict(schema=2, frames=a.frames, size=[W, H], ref_size=[RW, RH],
                  ref_resize='contain_white', vae_identity=identity(checkpoint / 'Wan2.2_VAE.pth'), vae_dtype=a.vae_dtype)
    if (out / 'cache_config.json').exists() and json.loads((out / 'cache_config.json').read_text()) != config and not a.rebuild:
        raise ValueError('Cache settings changed; choose fresh output or pass --rebuild')
    entries = []
    for row in rows:
        signature = fingerprint(dict(config=config, prompt=row['prompt'], inputs=[identity(row[k]) for k in ('video', 'animate2_reference_video', 'animate2_reference_image')]))
        entries.append(dict(file=f'clip_{row["key"]}.pt', signature=signature, split=row['split'], prompt=row['prompt'],
                            video=row['video'], scene=row.get('scene'), character=row.get('character')))
    manifest = dict(config=config, clips=entries)
    with (out / '.cache_manifest.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest_path = out / 'cache_manifest.json'
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest and not a.rebuild:
            raise ValueError('Selected inputs changed; use a fresh output directory or --rebuild')
        atomic_save(config, out / 'cache_config.json')
        atomic_save(manifest, manifest_path)
    from wanvendor.vae2_2 import Wan2_2_VAE
    vae = Wan2_2_VAE(vae_pth=str(checkpoint / 'Wan2.2_VAE.pth'), device=a.device,
                     dtype=torch.float32 if a.vae_dtype == 'float32' else torch.bfloat16)
    references = {}
    encoded = reused = 0
    started = time.time()
    rank_rows = list(zip(rows, entries))[a.rank::a.world]

    def progress():
        atomic_save(dict(rank=a.rank, pid=os.getpid(), encoded=encoded, reused=reused,
                         completed=encoded + reused, total=len(rank_rows), elapsed_seconds=time.time() - started),
                    out / f'progress_rank{a.rank}.json')

    progress()

    def encode(x, expected):
        with torch.inference_mode():
            result = vae.encode([x.to(a.device)])[0].to(dtype=torch.bfloat16, device='cpu')
        if tuple(result.shape) != expected or not torch.isfinite(result).all():
            raise ValueError(f'Invalid VAE latent: {tuple(result.shape)} expected {expected}')
        return result

    for row, entry in rank_rows:
        destination = out / entry['file']
        try:
            if destination.exists() and not a.rebuild:
                old = torch.load(destination, map_location='cpu', weights_only=True)
                if old.get('cache_signature') != entry['signature']:
                    raise ValueError(f'Stale cache {destination}; rerun with --rebuild')
                reused += 1
                if (encoded + reused) % 25 == 0:
                    progress()
                continue
            shape = (48, (a.frames - 1) // 4 + 1, H // 16, W // 16)
            latent = encode(read_video(row['video'], a.frames, W, H), shape)
            cond = encode(read_video(row['animate2_reference_video'], a.frames, W, H), shape)
            ref_path = row['animate2_reference_image']
            if ref_path not in references:
                references[ref_path] = encode(read_image(ref_path, RW, RH), (48, 1, RH // 16, RW // 16))
            atomic_save(dict(latent=latent, cond=cond, ref_latent=references[ref_path], prompt=row['prompt'],
                             video=row['video'], split=row['split'], scene=row.get('scene'), character=row.get('character'),
                             reference_image=ref_path, cache_signature=entry['signature']), destination, True)
            encoded += 1
            if (encoded + reused) % 25 == 0:
                progress()
            print(f'rank {a.rank}: encoded {encoded} {entry["file"]}', flush=True)
        except Exception as error:
            atomic_save(dict(file=entry['file'], error=str(error)), out / f'failure_rank{a.rank}.json')
            raise
    status = dict(rank=a.rank, encoded=encoded, reused=reused)
    progress()
    (out / f'failure_rank{a.rank}.json').unlink(missing_ok=True)
    atomic_save(status, out / f'status_rank{a.rank}.json')
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
