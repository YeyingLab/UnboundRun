"""Fused visibility with the reference engine geometry and token-pooling rules."""
from __future__ import annotations

import math

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from parkour_demo.backend.visibility_memory import OnlineVisibility
from unboundrun.geometry import rotation


@triton.jit
def _visible_tokens(WORLD, NORMAL, STATIC, DEPTH, IDS, TARGET_NORMAL, CAMERA, OUTPUT,
                    H: tl.constexpr, W: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr,
                    SY: tl.constexpr, SX: tl.constexpr, BLOCK: tl.constexpr):
    history = tl.program_id(0)
    token = tl.program_id(1)
    pixel = tl.arange(0, BLOCK)
    active = pixel < SY * SX
    row = token // TW * SY + pixel // SX
    column = token % TW * SX + pixel % SX
    offset = history * H * W + row * W + column
    wx = tl.load(WORLD + offset * 3, active, 0)
    wy = tl.load(WORLD + offset * 3 + 1, active, 0)
    wz = tl.load(WORLD + offset * 3 + 2, active, 0)
    nx = tl.load(NORMAL + offset * 3, active, 0)
    ny = tl.load(NORMAL + offset * 3 + 1, active, 0)
    nz = tl.load(NORMAL + offset * 3 + 2, active, 0)
    valid = tl.load(STATIC + offset, active, False)
    seen = tl.full((BLOCK,), False, tl.int1)
    for frame in tl.static_range(4):
        camera = CAMERA + frame * 14
        dx = wx - tl.load(camera + 9)
        dy = wy - tl.load(camera + 10)
        dz = wz - tl.load(camera + 11)
        z = dx * tl.load(camera) + dy * tl.load(camera + 1) + dz * tl.load(camera + 2)
        px = dx * tl.load(camera + 3) + dy * tl.load(camera + 4) + dz * tl.load(camera + 5)
        py = dx * tl.load(camera + 6) + dy * tl.load(camera + 7) + dz * tl.load(camera + 8)
        denominator = tl.where(z > 1.e-8, z, 1.)
        x = (px / denominator / tl.load(camera + 12) + 1) * W / 2 - .5
        y = (1 - py / denominator / tl.load(camera + 13)) * H / 2 - .5
        inside = (z > 0) & (x >= -.5) & (x < W - .5) & (y >= -.5) & (y < H - .5)
        safe_x = tl.minimum(tl.maximum(tl.where(x == x, x, 0.), 0.), W - 1.)
        safe_y = tl.minimum(tl.maximum(tl.where(y == y, y, 0.), 0.), H - 1.)
        ix = libdevice.nearbyint(safe_x).to(tl.int32)
        iy = libdevice.nearbyint(safe_y).to(tl.int32)
        target = frame * H * W + iy * W + ix
        depth = tl.load(DEPTH + target, active, 0).to(tl.float64)
        category = tl.load(IDS + target, active, 0)
        static = (category == 1) | (category == 2) | (category == 3) | (category == 6)
        depth_ok = tl.abs(depth - z) <= tl.maximum(2., .015 * tl.maximum(z, 0.))
        normal_dot = (nx * tl.load(TARGET_NORMAL + target * 3, active, 0) +
                      ny * tl.load(TARGET_NORMAL + target * 3 + 1, active, 0) +
                      nz * tl.load(TARGET_NORMAL + target * 3 + 2, active, 0))
        seen |= active & valid & inside & static & (depth > 0) & (tl.abs(depth) < float('inf')) & depth_ok & (normal_dot > .9)
    count = tl.sum(seen.to(tl.int32), 0)
    tl.store(OUTPUT + (history + 1) * TH * TW + token, count > .25 * SY * SX)


class FastOnlineVisibility(OnlineVisibility):
    """One fused token kernel instead of per-frame/per-history tensor operators.

    World positions remain float64; normals remain float32. The pixel tests,
    four-frame union and strict >25% token coverage threshold are unchanged.
    """
    def __init__(self, device, token_grid=(15, 26), capacity=192):
        super().__init__(device, token_grid)
        if self.device.type != 'cuda':
            raise ValueError('Fused visibility requires CUDA')
        self.capacity = capacity
        self.world_bank = self.normal_bank = self.static_bank = None

    def commit(self, index, current):
        if index != len(self.past) + 1:
            raise ValueError('Geometry must be committed in generation order')
        height, width = current['depth'].shape[1:]
        if self.world_bank is None or index > self.capacity:
            capacity = max(self.capacity * 2, index) if self.world_bank is not None else self.capacity
            world = torch.empty((capacity, height, width, 3), device=self.device, dtype=torch.float64)
            normals = torch.empty((capacity, height, width, 3), device=self.device, dtype=torch.float32)
            static = torch.empty((capacity, height, width), device=self.device, dtype=torch.bool)
            if self.world_bank is not None:
                world[:index - 1].copy_(self.world_bank[:index - 1])
                normals[:index - 1].copy_(self.normal_bank[:index - 1])
                static[:index - 1].copy_(self.static_bank[:index - 1])
            self.capacity = capacity
            self.world_bank, self.normal_bank, self.static_bank = world, normals, static
            self.past = {j: (world[j - 1], normals[j - 1], static[j - 1]) for j in range(1, index)}
        depth = current['depth'][-1]
        from parkour_demo.backend.visibility_memory import _static
        self.world_bank[index - 1].copy_(self._world(depth, current['cams'][-1]))
        self.normal_bank[index - 1].copy_(current['normals'][-1])
        self.static_bank[index - 1].copy_(_static(current['ids'][-1]) & torch.isfinite(depth) & (depth > 0))
        self.past[index] = (self.world_bank[index - 1], self.normal_bank[index - 1], self.static_bank[index - 1])

    @torch.inference_mode()
    def visible(self, index, current):
        if len(self.past) != index - 1:
            raise ValueError('Visibility may read only committed past geometry')
        th, tw = self.token_grid
        height, width = current['depth'].shape[1:]
        sy, sx = height // th, width // tw
        if (th * sy, tw * sx) != (height, width):
            raise ValueError('Geometry resolution must divide into the token grid')
        result = torch.zeros((index, th * tw), device=self.device, dtype=torch.bool)
        older = max(0, index - 5)
        if older:
            params = []
            for camera in current['cams']:
                tx = math.tan(math.radians(float(camera[6])) / 2)
                params.append(np.concatenate([rotation(camera).reshape(-1), camera[:3], [tx, tx * height / width]]))
            camera = torch.as_tensor(np.stack(params), device=self.device)
            _visible_tokens[(older, th * tw)](
                self.world_bank, self.normal_bank, self.static_bank,
                current['depth'], current['ids'], current['normals'], camera, result,
                height, width, th, tw, sy, sx, triton.next_power_of_2(sy * sx),
                num_warps=4, enable_fp_fusion=False)
        return result.cpu().numpy()
