"""Parkour tar frames: whitebox control, clip-first RGB style reference and text."""
from collections import OrderedDict
import io
import os
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image, ImageOps
import torch

from precompute_wan_magpie import atomic_save, fingerprint, identity
from wancond.paths import USER_ROOT

DEFAULT_PARKOUR = Path(os.environ.get('PARKOUR_DATA', USER_ROOT / 'data/GameCrafter-Parkour-v3'))
REFERENCE_TYPE = 'clip_first_rgb'
DATASET = 'parkour_v3'
APPEARANCES = {
    'default': 'natural daylight', 'golden': 'warm golden-hour sunlight',
    'night': 'nighttime with moonlight and illuminated windows',
    'overcast': 'overcast diffuse lighting and fog', 'snow': 'snow-covered surfaces and cold lighting',
    'autumn': 'warm autumn colors', 'palette': 'stylized varied material colors',
}


def default_prompt(scene, appearance):
    name = scene.split('_', 1)[-1].replace('_', ' ')
    look = APPEARANCES[appearance]
    return (f'First-person rooftop parkour gameplay in {name}, {look}. '
            'Follow the whitebox video camera, geometry and motion. '
            'Match the rendering style of the first RGB frame. Temporally consistent, detailed game graphics.')


def prepare(data_root, output, val_runs=1, seed=0, prompts_file=None):
    root, output = Path(data_root).resolve(), Path(output).resolve()
    prompts = json.loads(Path(prompts_file).read_text()) if prompts_file else {}
    if val_runs < 1:
        raise ValueError('At least one held-out run per scene is required')
    scenes = {}
    for meta in sorted(root.glob('data/*/*/index/meta.json')):
        run = meta.parent.parent
        scenes.setdefault(run.parent.name, []).append(run)
    if not scenes:
        raise ValueError(f'No Parkour runs under {root}/data')
    rows = []
    for scene, runs in scenes.items():
        if len(runs) <= val_runs:
            raise ValueError(f'{scene}: need more runs than --val-runs-per-scene')
        ordered = sorted(runs, key=lambda r: fingerprint([seed, scene, r.name]))
        held_out = set(ordered[:val_runs])
        for run in runs:
            index = run / 'index'
            meta = json.loads((index / 'meta.json').read_text())
            clips = json.loads((index / 'clips_81.json').read_text())
            episodes = np.load(index / 'episodes.npy', allow_pickle=False)
            if meta['fps'] != 16 or episodes.shape != (meta['frames'],):
                raise ValueError(f'Invalid fps or episode index: {run}')
            appearance = meta['appearance']
            prompt = prompts.get(f'{scene}/{appearance}', prompts.get(scene, default_prompt(scene, appearance)))
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f'Empty prompt: {run}')
            for clip in clips:
                start, end, episode = clip['start'], clip['end'], clip['episode']
                if (not 0 <= start < end <= len(episodes) or end - start != 81
                        or not np.all(episodes[start:end] == episode)):
                    raise ValueError(f'Invalid or episode-crossing clip: {run}: {clip}')
                for offset in range(start // 1600 * 1600, end, 1600):
                    if not (run / f'frames-{offset:06d}.tar').is_file():
                        raise FileNotFoundError(run / f'frames-{offset:06d}.tar')
                rows.append(dict(key=fingerprint([str(run), start, end, prompt])[:24],
                                 dataset=DATASET, reference_type=REFERENCE_TYPE,
                                 run=str(run), scene=scene, appearance=appearance,
                                 split='val' if run in held_out else 'train',
                                 start=start, end=end, episode=int(episode), reference_frame=start,
                                 fps=16, prompt=prompt.strip(),
                                 video=f'{run}#frames={start}:{end}'))
    if not rows:
        raise ValueError('No Parkour clips')
    output.mkdir(parents=True, exist_ok=True)
    for split in ('all', 'train', 'val'):
        selected = rows if split == 'all' else [r for r in rows if r['split'] == split]
        destination = output / f'metadata_{split}.jsonl'
        # Never replace a manifest that already identifies different training inputs.
        content = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in selected)
        if destination.exists() and destination.read_text() != content:
            raise ValueError(f'Manifest differs; choose a fresh output directory: {destination}')
        temporary = destination.with_suffix('.jsonl.tmp')
        temporary.write_text(content)
        temporary.replace(destination)
    summary = dict(dataset=DATASET, reference_type=REFERENCE_TYPE, fps=16,
                   conditioning=['whitebox_video', 'clip_first_rgb', 'prompt'],
                   scenes=len(scenes), runs=sum(map(len, scenes.values())), clips=len(rows),
                   counts={s: sum(r['split'] == s for r in rows) for s in ('train', 'val')},
                   split_unit='run', seed=seed, val_runs_per_scene=val_runs,
                   manifest=str(output / 'metadata_all.jsonl'))
    atomic_save(summary, output / 'preparation_summary.json')
    return summary


def load_rows(path):
    rows, seen, splits = [], set(), {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (row['dataset'] != DATASET or row['reference_type'] != REFERENCE_TYPE
                or row['reference_frame'] != row['start'] or row['end'] - row['start'] != 81
                or row['start'] < 0 or row['fps'] != 16
                or row['split'] not in ('train', 'val') or not row['prompt'].strip()):
            raise ValueError(f'Invalid Parkour row: {row}')
        if row['key'] in seen or (row['run'], row['start']) in seen:
            raise ValueError('Duplicate Parkour clip')
        if splits.setdefault(row['run'], row['split']) != row['split']:
            raise ValueError('The same run appears in training and validation')
        if row['video'] != f'{row["run"]}#frames={row["start"]}:{row["end"]}':
            raise ValueError('Clip video identity differs from its frame range')
        seen.update((row['key'], (row['run'], row['start'])))
        rows.append(row)
    if not rows or {r['split'] for r in rows} != {'train', 'val'}:
        raise ValueError('Both training and validation rows are required')
    return rows


def source_inputs(row):
    run = Path(row['run'])
    paths = [run / 'index' / name for name in ('meta.json', 'clips_81.json', 'episodes.npy')]
    paths += [run / f'frames-{s:06d}.tar' for s in range(row['start'] // 1600 * 1600, row['end'], 1600)]
    return [identity(p) for p in paths]


def cache_entry(row, config):
    return dict(file=f'clip_{row["key"]}.pt', signature=fingerprint(dict(config=config, row=row, inputs=source_inputs(row))),
                split=row['split'], prompt=row['prompt'], video=row['video'], scene=row['scene'],
                appearance=row['appearance'], reference_type=REFERENCE_TYPE, reference_frame=row['start'],
                key=row['key'])


class FrameReader:
    """Keep a few tar indices open; decode only requested paired frames, without extracting files."""
    def __init__(self, max_open=2):
        self.handles = OrderedDict()
        self.max_open = max_open

    def close(self):
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()

    def _tar(self, path):
        if path not in self.handles:
            handle = tarfile.open(path, 'r:')
            try:
                handle.getmembers()
            except BaseException:
                handle.close()
                raise
            self.handles[path] = handle
        self.handles.move_to_end(path)
        while len(self.handles) > self.max_open:
            self.handles.popitem(last=False)[1].close()
        return self.handles[path]

    def read(self, row, width, height):
        pairs = [[], []]
        source_size = None
        for frame in range(row['start'], row['end']):
            path = Path(row['run']) / f'frames-{frame // 1600 * 1600:06d}.tar'
            handle = self._tar(path)
            for channel, suffix in enumerate(('jpg', 'whitebox.jpg')):
                name = f'{frame:06d}.{suffix}'
                member = handle.getmember(name)
                if not member.isfile():
                    raise ValueError(f'Expected an image file: {path}:{name}')
                with handle.extractfile(member) as stream, Image.open(io.BytesIO(stream.read())) as image:
                    image = image.convert('RGB')
                    if source_size is None:
                        source_size = image.size
                    if image.size != source_size:
                        raise ValueError(f'RGB/whitebox frame size mismatch: {path}:{name}')
                    image = ImageOps.fit(image, (width, height), Image.Resampling.BICUBIC)
                    pairs[channel].append(np.asarray(image).copy())
        return tuple(torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).float().div(127.5).sub(1)
                     for frames in pairs)


def encode_clip(vae, reader, row, width, height, device):
    """The style image is the single first RGB frame, never a future-frame aggregate."""
    rgb, whitebox = reader.read(row, width, height)
    expected = (48, 21, height // 16, width // 16)

    def encode(video, shape):
        with torch.inference_mode():
            latent = vae.encode([video.to(device)])[0].to(device='cpu', dtype=torch.bfloat16)
        if tuple(latent.shape) != shape or not torch.isfinite(latent).all():
            raise ValueError(f'Invalid encoded latent: {tuple(latent.shape)}, expected {shape}')
        return latent

    return dict(latent=encode(rgb, expected), cond=encode(whitebox, expected),
                ref_latent=encode(rgb[:, :1], (48, 1, height // 16, width // 16)))


def validate_cached_clip(data, entry, config):
    for key, expected in (('cache_signature', entry['signature']), ('video', entry['video']),
                          ('split', entry['split']), ('prompt', entry['prompt']),
                          ('dataset', DATASET), ('reference_type', REFERENCE_TYPE),
                          ('reference_frame', entry['reference_frame'])):
        if data.get(key) != expected:
            raise ValueError(f'Stale or incompatible Parkour cache: {entry["file"]}: {key}')
    width, height = config['size']
    for key, frames in (('latent', 21), ('cond', 21), ('ref_latent', 1)):
        value = data[key]
        if (tuple(value.shape) != (48, frames, height // 16, width // 16)
                or value.dtype != torch.bfloat16 or not torch.isfinite(value).all()):
            raise ValueError(f'Invalid Parkour tensor: {entry["file"]}: {key}')
