"""Exact visibility memory with fused geometry and direct graph-input KV gathers."""
from __future__ import annotations

import time

import numpy as np
import torch
import triton
import triton.language as tl

from parkour_demo.backend.fast_visibility import FastOnlineVisibility
from parkour_demo.backend.visibility_memory import VisibilityMemory, select_history
from unboundrun.kv_cache import HistoryKVCache


@triton.jit
def _gather(BANK, POINTERS, FRAMES, CAPACITY: tl.constexpr, RECORD: tl.constexpr,
            LENGTH: tl.constexpr, BLOCK: tl.constexpr):
    layer = tl.program_id(1).to(tl.int64)
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < LENGTH
    slot = offset // RECORD
    frame = tl.load(FRAMES + slot, valid, 0)
    source = layer * CAPACITY * RECORD + frame * RECORD + offset % RECORD
    values = tl.load(BANK + source, valid, 0)
    destination = tl.load(POINTERS + layer).to(tl.pointer_type(tl.bfloat16))
    tl.store(destination + offset, values, valid)


@triton.jit
def _store(BANK, POINTERS, CAPACITY: tl.constexpr, RECORD: tl.constexpr,
           FRAME, SOURCE_OFFSET: tl.constexpr, BLOCK: tl.constexpr):
    layer = tl.program_id(1).to(tl.int64)
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < RECORD
    source = tl.load(POINTERS + layer).to(tl.pointer_type(tl.bfloat16))
    values = tl.load(source + SOURCE_OFFSET + offset, valid, 0)
    tl.store(BANK + layer * CAPACITY * RECORD + FRAME * RECORD + offset, values, valid)


class FastVisibilityMemory(VisibilityMemory):
    """Same retrieval, masks and sampling; reduce geometry launches and KV copies.

    Capacity limits GPU-resident KV; older immutable frames spill to CPU and
    are restored before retrieval. Historical frame IDs and masks are unchanged.
    Once captured, history is gathered directly into the graph's own KV inputs,
    avoiding the temporary assembled cache and its subsequent duplicate copy.
    """
    def __init__(self, engine, *, capacity=192, verify_graph=True):
        super().__init__(engine, verify_graph=verify_graph)
        self.capacity = max(2, capacity)
        self.geometry = FastOnlineVisibility(engine.device, capacity=capacity)
        keys, values = engine.kv['k'], engine.kv['v']
        self.layers, self.tokens = len(keys), keys[0].shape[1]
        self.head_shape = keys[0].shape[2:]
        self.record = keys[0].numel()
        if keys[0].dtype != torch.bfloat16 or keys[0].shape[0] != 1:
            raise ValueError('Native deployment fast memory requires batch-1 BF16 KV')
        self.storage = torch.empty((2 * self.layers, self.capacity, self.tokens, *self.head_shape),
                                   device=engine.device, dtype=torch.bfloat16)
        self.history_cache = HistoryKVCache(self.storage)
        self.history_buffer = torch.empty((2 * self.layers, 20 * self.tokens, *self.head_shape),
                                          device=engine.device, dtype=torch.bfloat16)
        self.pointer_inputs = {}
        self.frame_inputs = {}
        self._write(0, keys + values)
        self.bank.clear()

    def _pointers(self, tensors):
        addresses = tuple(t.data_ptr() for t in tensors)
        # Early eager caches have fresh addresses; retain only graph-stable ones.
        if self.engine.index >= 20 and addresses in self.pointer_inputs:
            return self.pointer_inputs[addresses]
        value = torch.tensor(addresses, device=self.engine.device, dtype=torch.int64)
        if self.engine.index >= 20:
            self.pointer_inputs[addresses] = value
        return value

    def _sync(self):
        if getattr(self.engine, 'memory_stream_synchronization', False):
            torch.cuda.current_stream(self.engine.device).synchronize()
        else:
            super()._sync()

    def _write(self, index, tensors):
        source_offset = (tensors[0].shape[1] - self.tokens) * int(np.prod(self.head_shape))
        def write(slot):
            _store[(triton.cdiv(self.record, 8192), 2 * self.layers)](
                self.storage, self._pointers(tensors), self.capacity, self.record, slot, source_offset, 8192,
                num_warps=8)
        self.history_cache.write(index, write)

    def _assemble(self, history):
        engine = self.engine
        key = (engine.size, min(engine.index, 20))
        if key in engine.graph_cache:
            state = engine.graph_cache[key]
            tensors = state['keys'] + state['values']
        else:
            length = len(history) * self.tokens
            tensors = [value[:length][None] for value in self.history_buffer]
        count = len(history)
        if count not in self.frame_inputs:
            self.frame_inputs[count] = torch.empty(count, device=engine.device, dtype=torch.int64)
        indices = self.frame_inputs[count]
        indices.copy_(torch.tensor(self.history_cache.ensure(history), dtype=torch.int64))
        _gather[(triton.cdiv(count * self.record, 8192), 2 * self.layers)](
            self.storage, self._pointers(tensors), indices, self.capacity, self.record,
            count * self.record, 8192, num_warps=8)
        engine.kv['k'], engine.kv['v'] = tensors[:self.layers], tensors[self.layers:]
        engine.kv['fidx'] = [list(history) for _ in range(self.layers)]

    def _prepare_attention(self, history, mask):
        engine = self.engine
        key = (tuple(engine.size), min(engine.index, 20))
        if key not in self.bias_inputs:
            self.bias_inputs[key] = torch.empty((1, self.tokens, len(history) * self.tokens),
                                                device=engine.device, dtype=torch.bfloat16)
        bias = self.bias_inputs[key]
        keep = np.concatenate([np.ones((1, self.tokens), dtype=bool), mask]).reshape(-1)
        hidden = torch.as_tensor(~keep, device=engine.device)
        bias.zero_().masked_fill_(hidden[None, None], float('-inf'))
        engine.kv.update(history_attention_bias=bias, history_bias_frames=list(history), history_bias_commit=True)

    def _clear_attention(self):
        for name in ('history_attention_bias', 'history_bias_frames', 'history_bias_commit'):
            self.engine.kv.pop(name, None)

    @torch.inference_mode()
    def denoise(self, condition):
        if self.current_geometry is None:
            raise ValueError('Supply current block geometry before model_step()')
        engine, index = self.engine, self.engine.index
        self._sync()
        start = time.perf_counter()
        current = self.geometry.upload(self.current_geometry)
        visible = self.geometry.visible(index, current)
        self._sync()
        visibility_done = time.perf_counter()
        frames, mask, retrieved = select_history(visible, index)
        selection_done = time.perf_counter()
        history = [0] + frames
        self._assemble(history)
        self._prepare_attention(history, mask)
        self._sync()
        assembly_done = time.perf_counter()
        try:
            output = self._sample(condition)
        finally:
            self._clear_attention()
        self._sync()
        sampling_done = time.perf_counter()
        self._write(index, engine.kv['k'] + engine.kv['v'])
        self.geometry.commit(index, current)
        if index >= 20:
            self.history_buffer = None
        self._sync()
        finish = time.perf_counter()
        self.last_metrics = dict(
            visibility_ms=(visibility_done - start) * 1000,
            selection_ms=(selection_done - visibility_done) * 1000,
            assembly_ms=(assembly_done - selection_done) * 1000,
            denoise_commit_ms=(sampling_done - assembly_done) * 1000,
            bank_write_ms=(finish - sampling_done) * 1000,
            memory_model_ms=(finish - start) * 1000,
            readable_history_latents=float(mask.sum() / self.tokens),
            history_latents=len(frames), retrieved_latents=len(retrieved),
            bank_latents=index + 1, bank_bytes=(index + 1) * 2 * self.layers * self.record * 2,
            reserved_bank_bytes=self.storage.numel() * self.storage.element_size(),
            gpu_bank_latents=len(self.history_cache.resident),
            cpu_archive_latents=len(self.history_cache.archive),
            cpu_archive_bytes=self.history_cache.archived_bytes)
        if hasattr(self, 'packed_prepare_ms'):
            self.last_metrics['packed_prepare_ms'] = self.packed_prepare_ms
            self.last_metrics['equivalent_dit_ms'] = self.last_metrics['denoise_commit_ms'] + self.packed_prepare_ms
        return output

    def detach(self):
        super().detach()
        self.history_cache.clear()
        self.storage = self.history_buffer = None
        self.pointer_inputs.clear()
