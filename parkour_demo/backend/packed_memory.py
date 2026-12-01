"""Cache historical RoPE while preserving dense masked SDPA attention.

The public runtime selects backend="dense". The optional FlashAttention branch
is retained as an internal implementation detail and is not a public preset.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import triton
import triton.language as tl

from parkour_demo.backend.fast_memory import FastVisibilityMemory


@triton.jit
def _pack_history(BANK, OUTPUT, POINTERS, FRAMES, SELECTED, FREQUENCY, NVALID,
                  CAP: tl.constexpr, P: tl.constexpr, HEADS: tl.constexpr, D: tl.constexpr,
                  LAYERS: tl.constexpr, MAXKEY: tl.constexpr, BLOCK: tl.constexpr):
    layer = tl.program_id(1).to(tl.int64)
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = offset // (HEADS * D // 2)
    feature = offset % (HEADS * D // 2)
    valid = token < NVALID
    selected = tl.load(SELECTED + token, valid, 0)
    slot, spatial = selected // P, selected % P
    frame = tl.load(FRAMES + slot, valid, 0).to(tl.int64)
    record: tl.constexpr = P * HEADS * D
    source = layer * CAP * record + frame * record + spatial * HEADS * D + feature * 2
    x = tl.load(BANK + source, valid, 0).to(tl.float32)
    y = tl.load(BANK + source + 1, valid, 0).to(tl.float32)
    freq = selected * D + (feature % (D // 2)) * 2
    cosine = tl.load(FREQUENCY + freq, valid, 0)
    sine = tl.load(FREQUENCY + freq + 1, valid, 0)
    destination = layer * MAXKEY * HEADS * D + token * HEADS * D + feature * 2
    # Match CUDA's complex64 multiply rounding used by the reference RoPE.
    real = tl.fma(x, cosine, -y * sine)
    imaginary = tl.fma(x, sine, y * cosine)
    tl.store(OUTPUT + destination, real, valid)
    tl.store(OUTPUT + destination + 1, imaginary, valid)
    value_source = source + LAYERS * CAP * record
    value_destination = destination + LAYERS * MAXKEY * HEADS * D
    tl.store(OUTPUT + value_destination, tl.load(BANK + value_source, valid, 0), valid)
    tl.store(OUTPUT + value_destination + 1, tl.load(BANK + value_source + 1, valid, 0), valid)
    # Immutable reference KV can also be placed before denoising; only the
    # current block's Q/K/V need new computation on each forward pass.
    ref_valid = offset < P * HEADS * D
    ref_k = tl.load(POINTERS + layer).to(tl.pointer_type(tl.bfloat16))
    ref_v = tl.load(POINTERS + LAYERS + layer).to(tl.pointer_type(tl.bfloat16))
    ref_destination = layer * MAXKEY * HEADS * D + (NVALID + P) * HEADS * D + offset
    tl.store(OUTPUT + ref_destination, tl.load(ref_k + offset, ref_valid, 0), ref_valid)
    tl.store(OUTPUT + ref_destination + LAYERS * MAXKEY * HEADS * D,
             tl.load(ref_v + offset, ref_valid, 0), ref_valid)


@triton.jit
def _pack_current(K, V, OUT_K, OUT_V, LENGTH, P: tl.constexpr, REF: tl.constexpr,
                  DIM: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = offset < P * DIM
    history = tl.load(LENGTH + 1) - P - REF
    target = history * DIM + offset
    tl.store(OUT_K + target, tl.load(K + offset, active, 0), active)
    tl.store(OUT_V + target, tl.load(V + offset, active, 0), active)


class PackedVisibilityMemory(FastVisibilityMemory):
    def __init__(self, engine, *, capacity=192, verify_graph=True, backend='dense'):
        super().__init__(engine, capacity=capacity, verify_graph=verify_graph)
        self.backend = backend
        self.dense_masks = {}
        heads, dim = self.head_shape
        self.max_key = 22 * self.tokens  # sink + 19 history + current + style reference
        self.packed = torch.empty((2 * self.layers, self.max_key, heads, dim),
                                  device=engine.device, dtype=torch.bfloat16)
        self.selected = torch.empty(20 * self.tokens, device=engine.device, dtype=torch.int32)
        self.cu_query = torch.tensor([0, self.tokens], device=engine.device, dtype=torch.int32)
        self.cu_key = torch.tensor([0, self.max_key], device=engine.device, dtype=torch.int32)
        self.frequency = torch.view_as_real(engine.model.rope._grid_freqs(20, 15, 26, engine.device)).contiguous()
        self.last_packed_count = 0

    def _prepare_attention(self, history, mask):
        engine = self.engine
        start = time.perf_counter()
        keep = np.concatenate([np.ones((1, self.tokens), dtype=bool), mask]).reshape(-1)
        selected = (np.arange(len(keep), dtype=np.int32) if self.backend == 'dense'
                    else np.flatnonzero(keep).astype(np.int32))
        count = len(selected)
        self.selected[:count].copy_(torch.from_numpy(selected))
        self.cu_key.copy_(torch.tensor([0, count + 2 * self.tokens], dtype=torch.int32))
        self.active_length = count + 2 * self.tokens
        if self.backend == 'dense':
            length = self.active_length
            if length not in self.dense_masks:
                self.dense_masks[length] = torch.empty((1, 1, self.tokens, (length + 7) // 8 * 8),
                                                       device=engine.device, dtype=torch.bfloat16)
            self.dense_bias = self.dense_masks[length][..., :length]
            self.dense_bias.zero_()
            hidden = torch.as_tensor(~keep, device=engine.device)
            self.dense_bias[..., :len(keep)].masked_fill_(hidden[None, None, None], float('-inf'))
        elements = max(count * int(np.prod(self.head_shape)) // 2, self.record)
        _pack_history[(triton.cdiv(elements, 2048), self.layers)](
            self.storage, self.packed, self._pointers(engine.kv['ref_k'] + engine.kv['ref_v']),
            self.frame_inputs[len(history)], self.selected, self.frequency, count,
            self.capacity, self.tokens, self.head_shape[0], self.head_shape[1], self.layers,
            self.max_key, 2048, num_warps=4, enable_fp_fusion=False)
        engine.kv['history_packed_attention'] = self.attend
        self.last_packed_count = count
        self._sync()
        self.packed_prepare_ms = (time.perf_counter() - start) * 1000

    def _clear_attention(self):
        self.engine.kv.pop('history_packed_attention', None)

    def attend(self, query, key, value, layer):
        packed_k, packed_v = self.packed[layer], self.packed[self.layers + layer]
        _pack_current[(triton.cdiv(self.record, 4096),)](
            key, value, packed_k, packed_v, self.cu_key, self.tokens, self.tokens,
            int(np.prod(self.head_shape)), 4096, num_warps=4)
        if self.backend == 'dense':
            from gamemaster.models.gamemaster_dit import sdpa
            length = self.active_length
            return sdpa(query, packed_k[:length][None], packed_v[:length][None], self.dense_bias)
        output = torch.ops.aten._flash_attention_forward(
            query[0], packed_k, packed_v, self.cu_query, self.cu_key,
            self.tokens, self.max_key, 0., False, False)[0]
        return output[None]

    def detach(self):
        super().detach()
        self.packed = None
