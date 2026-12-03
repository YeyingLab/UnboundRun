"""CUDA parity checks for fused visibility and raw-KV storage operations."""
import unittest

import numpy as np
import torch


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class FastMemoryTests(unittest.TestCase):
    def test_memory_assembly_restores_evicted_slots_without_changing_frame_ids(self):
        from types import SimpleNamespace
        from unboundrun.kv_cache import HistoryKVCache
        from parkour_demo.backend.fast_memory import FastVisibilityMemory
        memory = FastVisibilityMemory.__new__(FastVisibilityMemory)
        memory.layers, memory.tokens, memory.head_shape = 2, 4, (2, 4)
        memory.capacity, memory.record = 20, 32
        memory.engine = SimpleNamespace(device='cuda', index=40, size=(832, 480),
                                        graph_cache={}, kv={})
        memory.storage = torch.empty(4, 20, 4, 2, 4, device='cuda', dtype=torch.bfloat16)
        memory.history_cache = HistoryKVCache(memory.storage)
        memory.history_buffer = torch.empty(4, 80, 2, 4, device='cuda', dtype=torch.bfloat16)
        memory.pointer_inputs, memory.frame_inputs = {}, {}
        expected = {}
        address = memory.storage.data_ptr()
        for frame in range(40):
            values = [torch.full((1, 12, 2, 4), frame + layer * 40,
                                 device='cuda', dtype=torch.bfloat16) for layer in range(4)]
            expected[frame] = [value[:, -4:].clone() for value in values]
            memory._write(frame, values)
        history = [0, 1, 7, 39, 21, 4]
        memory._assemble(history)
        for layer, actual in enumerate(memory.engine.kv['k'] + memory.engine.kv['v']):
            want = torch.cat([expected[frame][layer] for frame in history], dim=1)
            torch.testing.assert_close(actual, want, rtol=0, atol=0)
        self.assertEqual(memory.engine.kv['fidx'], [history, history])
        self.assertEqual(memory.storage.data_ptr(), address)
        self.assertEqual(memory.capacity, 20)

    def test_gather_keeps_requested_temporal_order_at_each_layer(self):
        from parkour_demo.backend.fast_memory import _gather
        import triton
        layers, capacity, tokens, dim = 4, 9, 4, 8
        bank = torch.arange(layers * capacity * tokens * dim, device='cuda').to(torch.bfloat16)
        bank = bank.reshape(layers, capacity, tokens, 2, 4)
        history = [0, 5, 1, 8]
        outputs = [torch.empty(1, len(history) * tokens, 2, 4, device='cuda', dtype=torch.bfloat16)
                   for _ in range(layers)]
        pointers = torch.tensor([value.data_ptr() for value in outputs], device='cuda', dtype=torch.int64)
        frames = torch.tensor(history, device='cuda')
        record, length = tokens * dim, len(history) * tokens * dim
        _gather[(triton.cdiv(length, 256), layers)](bank, pointers, frames, capacity, record, length, 256)
        for layer, output in enumerate(outputs):
            torch.testing.assert_close(output[0], bank[layer, history].reshape(-1, 2, 4), rtol=0, atol=0)

    def test_commit_copies_only_the_current_raw_kv(self):
        from parkour_demo.backend.fast_memory import _store
        import triton
        layers, capacity, tokens, dim = 4, 9, 4, 8
        bank = torch.zeros(layers, capacity, tokens, 2, 4, device='cuda', dtype=torch.bfloat16)
        sources = [torch.randn(1, 3 * tokens, 2, 4, device='cuda', dtype=torch.bfloat16)
                   for _ in range(layers)]
        pointers = torch.tensor([value.data_ptr() for value in sources], device='cuda', dtype=torch.int64)
        record = tokens * dim
        _store[(triton.cdiv(record, 256), layers)](bank, pointers, capacity, record, 3, 2 * record, 256)
        for layer, source in enumerate(sources):
            torch.testing.assert_close(bank[layer, 3], source[0, -tokens:], rtol=0, atol=0)
        self.assertTrue(bool((bank[:, :3] == 0).all()))
        self.assertTrue(bool((bank[:, 4:] == 0).all()))

    def test_fused_visibility_preserves_occlusion_and_current_block_union(self):
        from parkour_demo.backend.fast_visibility import FastOnlineVisibility
        from parkour_demo.backend.visibility_memory import OnlineVisibility
        reference = OnlineVisibility('cuda', token_grid=(1, 1))
        fast = FastOnlineVisibility('cuda', token_grid=(1, 1), capacity=3)
        normals = np.zeros((4, 16, 16, 3), np.float32)
        normals[..., 0] = -1
        geometry = dict(depth=np.full((4, 16, 16), 100, np.float32),
                        ids=np.full((4, 16, 16), 2, np.uint8), normals=normals,
                        cams=np.tile([0., 0., 0., 0., 0., 0., 80.], (4, 1)))
        current = reference.upload(geometry)
        for index in range(1, 6):
            reference.commit(index, current)
            fast.commit(index, current)
        geometry['depth'][:] = 50
        for one_visible_frame in (False, True):
            if one_visible_frame:
                geometry['depth'][2] = 100
            current = reference.upload(geometry)
            actual, expected = fast.visible(6, current), reference.visible(6, current)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(bool(actual[1, 0]), one_visible_frame)


if __name__ == '__main__':
    unittest.main()
