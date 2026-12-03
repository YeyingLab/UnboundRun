"""Exact-geometry memory adapter for the resident deployment sampler.

The adapter keeps the deployment's sampler, VAE streams and CUDA Graphs. A
persistent mask tensor is copied before replay, so every replay reads the new
visibility mask. Geometry arrives one four-frame block at a time; historical
surface supports are stored only after their RGB latent has been committed.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from unboundrun.geometry import rotation


def select_history(visible, index, local=4, slots=19, minimum=.05):
    """The paper's retrieval, newest-first filling, and recent-context policy."""
    visible = np.asarray(visible, dtype=bool)
    if visible.ndim != 2 or len(visible) != index:
        raise ValueError('Expected visibility indexed by all past latent IDs')
    recent = list(range(max(1, index - local), index))
    older = np.arange(1, max(1, index - local))
    scores = visible[older].mean(1) if len(older) else np.zeros(0)
    order = older[np.lexsort((-older, -scores))]
    retrieved = [int(j) for j in order[:slots - local] if scores[j - 1] >= minimum]
    picked = list(retrieved)
    for j in older[::-1]:
        if len(picked) >= slots - local:
            break
        if int(j) not in picked:
            picked.append(int(j))
    frames = sorted(picked) + recent
    readable = np.ones((len(frames), visible.shape[1]), dtype=bool)
    chosen = set(retrieved)
    for row, j in enumerate(frames):
        if j in chosen:
            readable[row] = visible[j]
    return frames, readable, retrieved


def _static(ids):
    return (ids == 1) | (ids == 2) | (ids == 3) | (ids == 6)


class OnlineVisibility:
    """Compute the four-frame visibility union from raw engine buffers.

    Double-precision positions follow the evaluation's camera conventions.
    Geometry can be recorded or live; no precomputed visibility is consumed.
    """
    def __init__(self, device, token_grid=(15, 26), history_batch=16):
        self.device = torch.device(device)
        self.token_grid = token_grid
        self.history_batch = history_batch
        self.past = {}
        self.grid = None

    def upload(self, geometry):
        result = {key: torch.as_tensor(geometry[key], device=self.device)
                  for key in ('depth', 'ids', 'normals')}
        result['normals'] = result['normals'].float()
        result['cams'] = np.asarray(geometry['cams'], dtype=np.float64)
        if result['depth'].ndim != 3 or len(result['depth']) != 4:
            raise ValueError('Expected exactly four current geometry frames')
        return result

    def _world(self, depth, camera):
        height, width = depth.shape
        if self.grid is None:
            yy, xx = torch.meshgrid(torch.arange(height, device=self.device, dtype=torch.float64),
                                    torch.arange(width, device=self.device, dtype=torch.float64), indexing='ij')
            self.grid = (2 * (xx + .5) / width - 1, 1 - 2 * (yy + .5) / height)
        xx, yy = self.grid
        tx = math.tan(math.radians(float(camera[6])) / 2)
        rays = torch.stack([torch.ones_like(xx), xx * tx, yy * tx * height / width], -1)
        matrix = torch.as_tensor(rotation(camera), device=self.device)
        centre = torch.as_tensor(camera[:3], device=self.device)
        return (rays @ matrix) * depth.double()[..., None] + centre

    def commit(self, index, current):
        if index != len(self.past) + 1:
            raise ValueError('Geometry must be committed in generation order')
        depth = current['depth'][-1]
        self.past[index] = (
            self._world(depth, current['cams'][-1]),
            current['normals'][-1].clone(),
            (_static(current['ids'][-1]) & torch.isfinite(depth) & (depth > 0)).clone(),
        )

    @torch.inference_mode()
    def visible(self, index, current):
        if len(self.past) != index - 1:
            raise ValueError('Visibility may read only committed past geometry')
        th, tw = self.token_grid
        height, width = current['depth'].shape[1:]
        sy, sx = height // th, width // tw
        if (th * sy, tw * sx) != (height, width):
            raise ValueError('Geometry resolution must divide into the token grid')
        result = torch.zeros((index, th * tw), dtype=torch.bool, device=self.device)
        # Recent history is readable in full and needs no visibility computation.
        older = list(range(1, max(1, index - 4)))
        for start in range(0, len(older), self.history_batch):
            ids = older[start:start + self.history_batch]
            world = torch.stack([self.past[j][0] for j in ids])
            normals = torch.stack([self.past[j][1] for j in ids])
            valid = torch.stack([self.past[j][2] for j in ids])
            seen = torch.zeros_like(valid)
            for t, camera in enumerate(current['cams']):
                matrix = torch.as_tensor(rotation(camera), device=self.device)
                centre = torch.as_tensor(camera[:3], device=self.device)
                projected = (world - centre) @ matrix.T
                z = projected[..., 0]
                denominator = torch.where(z > 1e-8, z, 1.)
                tx = math.tan(math.radians(float(camera[6])) / 2)
                x = (projected[..., 1] / denominator / tx + 1) * width / 2 - .5
                y = (1 - projected[..., 2] / denominator / (tx * height / width)) * height / 2 - .5
                inside = (z > 0) & (x >= -.5) & (x < width - .5) & (y >= -.5) & (y < height - .5)
                ix = torch.nan_to_num(x).clamp(0, width - 1).round().long()
                iy = torch.nan_to_num(y).clamp(0, height - 1).round().long()
                depth = current['depth'][t][iy, ix]
                target_valid = _static(current['ids'][t][iy, ix]) & torch.isfinite(depth) & (depth > 0)
                depth_ok = (depth - z).abs() <= (.015 * z.clamp_min(0)).clamp_min(2.)
                normal_ok = (normals * current['normals'][t][iy, ix]).sum(-1) > .9
                seen |= valid & inside & target_valid & depth_ok & normal_ok
            # Integer pooling is exactly the paper's strict >0.25 coverage test.
            pooled = seen.reshape(len(ids), th, sy, tw, sx).sum((2, 4)) > .25 * sy * sx
            result[ids] = pooled.flatten(1)
        return result.cpu().numpy()


class VisibilityMemory:
    """Attach to one GraphEngine/PipelineEngine session after engine.start()."""
    def __init__(self, engine, *, verify_graph=True):
        if engine.graph_cache:
            raise ValueError('Attach visibility memory before warming CUDA Graphs')
        self.engine = engine
        self.original_denoise = engine.denoise
        self.geometry = OnlineVisibility(engine.device, token_grid=tuple(v // 2 for v in engine.shape[-2:]))
        self.current_geometry = None
        self.bank = {0: ([v.clone() for v in engine.kv['k']], [v.clone() for v in engine.kv['v']])}
        self.bias_inputs = {}
        self.graph_checks = []
        self.verify_graph = verify_graph
        self.last_metrics = {}
        self.bank_bytes = sum(v.numel() * v.element_size() for tensors in self.bank[0] for v in tensors)
        engine.denoise = self.denoise

    def detach(self):
        self.engine.denoise = self.original_denoise
        self.bank.clear()
        self.geometry.past.clear()

    def _sync(self):
        torch.cuda.synchronize(self.engine.device)

    def _sample(self, condition, *, check=None):
        engine = self.engine
        if check is None:
            check = self.verify_graph and engine.graph_enabled and engine.index in (20, 21)
        if not check:
            return self.original_denoise(condition)
        original = engine.kv
        noise, renoise = engine.noise.get_state(), engine.renoise.get_state()
        # Forward commits allocate new tensors; only list metadata needs copying.
        engine.kv = dict(original, k=list(original['k']), v=list(original['v']),
                         fidx=[list(row) for row in original['fidx']])
        engine.graph_enabled = False
        try:
            eager = self.original_denoise(condition).clone()
            eager_kv = [v[:, -390:].clone() for v in engine.kv['k'] + engine.kv['v']]
        finally:
            engine.kv = original
            engine.graph_enabled = True
            engine.noise.set_state(noise)
            engine.renoise.set_state(renoise)
        actual = self.original_denoise(condition)
        torch.testing.assert_close(actual, eager, rtol=2e-3, atol=2e-3)
        current = [v[:, -390:] for v in engine.kv['k'] + engine.kv['v']]
        for output, expected in zip(current, eager_kv):
            torch.testing.assert_close(output, expected, rtol=2e-3, atol=2e-3)
        self.graph_checks.append(dict(latent=engine.index,
            max_latent_difference=float((actual - eager).abs().max()),
            max_kv_difference=max(float((a - b).abs().max()) for a, b in zip(current, eager_kv))))
        return actual

    @torch.inference_mode()
    def denoise(self, condition):
        if self.current_geometry is None:
            raise ValueError('Supply current block geometry before model_step()')
        engine = self.engine
        k = engine.index
        self._sync()
        start = time.perf_counter()
        current = self.geometry.upload(self.current_geometry)
        visible = self.geometry.visible(k, current)
        self._sync()
        after_visibility = time.perf_counter()
        frames, mask, retrieved = select_history(visible, k)
        after_selection = time.perf_counter()
        history = [0] + frames
        layers = len(engine.kv['k'])
        engine.kv['k'] = [torch.cat([self.bank[j][0][layer] for j in history], 1) for layer in range(layers)]
        engine.kv['v'] = [torch.cat([self.bank[j][1][layer] for j in history], 1) for layer in range(layers)]
        engine.kv['fidx'] = [list(history) for _ in range(layers)]
        tokens = visible.shape[1]
        key = (tuple(engine.size), min(k, 20))
        if key not in self.bias_inputs:
            # GraphEngine captures this pointer. Keep it alive across replays.
            self.bias_inputs[key] = torch.empty((1, tokens, len(history) * tokens),
                                                device=engine.device, dtype=torch.bfloat16)
        bias = self.bias_inputs[key]
        keep = np.concatenate([np.ones((1, tokens), dtype=bool), mask]).reshape(-1)
        hidden = torch.as_tensor(~keep, device=engine.device)
        bias.zero_().masked_fill_(hidden[None, None], float('-inf'))
        engine.kv.update(history_attention_bias=bias, history_bias_frames=list(history), history_bias_commit=True)
        self._sync()
        after_assembly = time.perf_counter()
        try:
            output = self._sample(condition)
        finally:
            for name in ('history_attention_bias', 'history_bias_frames', 'history_bias_commit'):
                engine.kv.pop(name, None)
        self._sync()
        after_sampling = time.perf_counter()
        self.bank[k] = ([v[:, -tokens:].clone() for v in engine.kv['k']],
                        [v[:, -tokens:].clone() for v in engine.kv['v']])
        self.bank_bytes += sum(v.numel() * v.element_size() for tensors in self.bank[k] for v in tensors)
        self.geometry.commit(k, current)
        self._sync()
        finish = time.perf_counter()
        self.last_metrics = dict(
            visibility_ms=(after_visibility - start) * 1000,
            selection_ms=(after_selection - after_visibility) * 1000,
            assembly_ms=(after_assembly - after_selection) * 1000,
            denoise_commit_ms=(after_sampling - after_assembly) * 1000,
            bank_write_ms=(finish - after_sampling) * 1000,
            memory_model_ms=(finish - start) * 1000,
            readable_history_latents=float(mask.sum() / tokens),
            history_latents=len(frames), retrieved_latents=len(retrieved),
            bank_latents=len(self.bank), bank_bytes=self.bank_bytes,
        )
        return output
