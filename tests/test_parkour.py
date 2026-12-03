"""Parkour-specific checks: run isolation, tar boundaries, first-frame provenance and gradients."""
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from gamemaster.flow_match import FlowMatchScheduler
from gamemaster.models.gamemaster_dit import GameMasterDiT, tiny_config
from wancond.cache_io import identity
from unboundrun.training.teacher import stage0_loss, stage1_loss
from unboundrun.training.verify_cache import verify
from wancond.cond import attach_cond
from wancond.cached_dataset import collate, WanCondData, cache_splits
from wancond.parkour_data import (DATASET, REFERENCE_TYPE, FrameReader, cache_entry,
                                 encode_clip, load_rows, prepare, validate_cached_clip)


class RecordingVAE:
    def __init__(self):
        self.inputs = []

    def encode(self, videos):
        video = videos[0]
        self.inputs.append(video.clone())
        _, frames, height, width = video.shape
        latent = torch.nn.functional.adaptive_avg_pool3d(video.mean(0, keepdim=True),
                                                        ((frames - 1) // 4 + 1, height // 16, width // 16))
        return [latent.expand(48, -1, -1, -1).clone()]


def make_source(root):
    for number, appearance in enumerate(('default', 'night')):
        run = root / 'data/01_Test_Courtyard' / f'pk3_{appearance}_s{number}'
        index = run / 'index'
        index.mkdir(parents=True)
        (index / 'meta.json').write_text(json.dumps(dict(fps=16, frames=1700, appearance=appearance)))
        (index / 'clips_81.json').write_text(json.dumps([dict(start=1590, end=1671, episode=0)]))
        np.save(index / 'episodes.npy', np.zeros(1700, dtype=np.int32))
        for shard in (0, 1600):
            with tarfile.open(run / f'frames-{shard:06d}.tar', 'w') as handle:
                for frame in range(max(1590, shard), min(1671, shard + 1600)):
                    for suffix, color in (('jpg', (frame % 255, 60, 90)), ('whitebox.jpg', (180, 180, 180))):
                        image = Image.new('RGB', (64, 32), color)
                        buffer = io.BytesIO()
                        image.save(buffer, format='JPEG')
                        raw = buffer.getvalue()
                        info = tarfile.TarInfo(f'{frame:06d}.{suffix}')
                        info.size = len(raw)
                        handle.addfile(info, io.BytesIO(raw))
    return root


class ParkourRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_run_split_and_first_frame_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = make_source(Path(directory))
            out = root / 'metadata'
            summary = prepare(root, out)
            rows = load_rows(out / 'metadata_all.jsonl')
            self.assertEqual(summary['counts'], dict(train=1, val=1))
            self.assertEqual(summary, prepare(root, out))
            self.assertNotEqual(rows[0]['prompt'], rows[1]['prompt'])
            self.assertNotEqual(rows[0]['run'], rows[1]['run'])
            self.assertTrue(all(r['reference_frame'] == r['start'] for r in rows))
            bad = dict(rows[0], key='other', split='val' if rows[0]['split'] == 'train' else 'train', start=0, end=81,
                       reference_frame=0, video=f'{rows[0]["run"]}#frames=0:81')
            (out / 'bad.jsonl').write_text('\n'.join(json.dumps(r) for r in [*rows, bad]))
            with self.assertRaisesRegex(ValueError, 'same run'):
                load_rows(out / 'bad.jsonl')
            episodes = Path(rows[0]['run']) / 'index/episodes.npy'
            array = np.load(episodes)
            array[1600] = 1
            np.save(episodes, array)
            with self.assertRaisesRegex(ValueError, 'episode-crossing'):
                prepare(root, root / 'invalid')

    def test_tar_style_reference_cache_verification_and_backward(self):
        with tempfile.TemporaryDirectory() as directory:
            root = make_source(Path(directory))
            prepare(root, root / 'metadata')
            metadata = root / 'metadata/metadata_all.jsonl'
            rows = load_rows(metadata)
            checkpoint = root / 'checkpoint'
            (checkpoint / 'google/umt5-xxl').mkdir(parents=True)
            for name in ('Wan2.2_VAE.pth', 'models_t5_umt5-xxl-enc-bf16.pth', 'google/umt5-xxl/tokenizer_config.json'):
                (checkpoint / name).touch()
            cache = root / 'cache'
            cache.mkdir()
            config = dict(dataset=DATASET, reference_type=REFERENCE_TYPE, frames=81, fps=16,
                          size=[64, 32], ref_size=[64, 32], first_frame_condition=True,
                          vae_identity=identity(checkpoint / 'Wan2.2_VAE.pth'))
            entries = [cache_entry(row, config) for row in rows]
            (cache / 'cache_manifest.json').write_text(json.dumps(dict(config=config, clips=entries)))
            torch.save(dict(emb={p: torch.zeros(512, 4096) for p in ['', *(r['prompt'] for r in rows)]},
                            text_len=512, model_identity=identity(checkpoint / 'models_t5_umt5-xxl-enc-bf16.pth')),
                       cache / 'text_table.pt')
            reader = FrameReader()
            try:
                for row, entry in zip(rows, entries):
                    vae = RecordingVAE()
                    data = encode_clip(vae, reader, row, 64, 32, 'cpu')
                    self.assertEqual([v.shape[1] for v in vae.inputs], [81, 81, 1])
                    self.assertTrue(torch.equal(vae.inputs[2], vae.inputs[0][:, :1]))
                    self.assertFalse(torch.equal(vae.inputs[2], vae.inputs[0][:, -1:]))
                    self.assertFalse(torch.equal(vae.inputs[0], vae.inputs[1]))
                    self.assertEqual(tuple(data['ref_latent'].shape), (48, 1, 2, 4))
                    data.update(cache_signature=entry['signature'], video=row['video'], prompt=row['prompt'],
                                split=row['split'], dataset=DATASET, reference_type=REFERENCE_TYPE,
                                reference_frame=row['start'])
                    validate_cached_clip(data, entry, config)
                    torch.save(data, cache / entry['file'])
            finally:
                reader.close()
            result = verify(cache, metadata, checkpoint)
            self.assertTrue(result['full_dataset'])
            train, val = cache_splits(cache)
            dataset = WanCondData(cache, train + val)
            batch = collate([dataset[0]])
            self.assertTrue(batch['cover'].eq(1).all())
            ref = dict(lat=batch['ref_lat'], slots=batch['ref_slots'], cover=batch['cover'])
            ref['lat'].requires_grad_(True)
            for stage in (0, 1):
                ref['lat'].grad = None
                model = attach_cond(GameMasterDiT(**tiny_config(), causal=stage == 1, zero_init_head=False))
                model.use_gradient_checkpointing = True
                inputs = (model, FlowMatchScheduler(), batch['latent'], batch['cond'], batch['context'])
                # Zero text makes the image/control the only non-noise conditions in this fixture.
                loss = stage0_loss(*inputs, 1., ref) if stage == 0 else stage1_loss(*inputs, ref)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertGreater(float(model.cond_embedding.weight.grad.abs().sum()), 0)
                self.assertGreater(float(ref['lat'].grad.abs().sum()), 0)
            entry = entries[0]
            data = torch.load(cache / entry['file'], weights_only=True)
            data['reference_frame'] += 1
            torch.save(data, cache / entry['file'])
            with self.assertRaisesRegex(ValueError, 'reference_frame'):
                verify(cache, metadata, checkpoint)
            # An index change must invalidate the signature before training resumes.
            index = Path(rows[0]['run']) / 'index/clips_81.json'
            index.write_text(index.read_text() + '\n')
            self.assertNotEqual(cache_entry(rows[0], config)['signature'], entry['signature'])

    def test_stage0_always_anchors_and_excludes_first_frame_loss(self):
        class Prediction(torch.nn.Module):
            def __init__(self, first_value):
                super().__init__()
                self.first_value = first_value

            def forward(self, x, timestep, context, ref=None):
                self.input = x.detach().clone()
                self.timestep = timestep.detach().clone()
                result = torch.zeros_like(x[:, :48])
                result[:, :, 0] = self.first_value
                return result

        latent = torch.randn(1, 48, 3, 2, 4)
        cond = torch.randn_like(latent)
        losses = []
        for first_value in (0., 1e6):
            model = Prediction(first_value)
            torch.manual_seed(10)
            loss = stage0_loss(model, FlowMatchScheduler(), latent, cond, torch.zeros(1, 8, 4096), 1., None)
            self.assertTrue(torch.equal(model.input[:, :48, 0], latent[:, :, 0]))
            self.assertEqual(float(model.timestep[:, 0].abs().sum()), 0.)
            losses.append(loss)
        self.assertEqual(float(losses[0]), float(losses[1]))


if __name__ == '__main__':
    unittest.main()
