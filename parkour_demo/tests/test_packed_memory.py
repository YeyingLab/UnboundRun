"""Verify compacted keys retain their spatial/slot RoPE and visible read set."""
import unittest

import torch
import torch.nn.functional as F


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class PackedMemoryTests(unittest.TestCase):
    def test_fused_history_matches_reference_rope_and_raw_values(self):
        import triton
        from gamemaster.models.gamemaster_dit import Rope3D
        from parkour_demo.backend.packed_memory import _pack_history
        layers, capacity, tokens, heads, dim, maximum = 2, 7, 6, 2, 12, 48
        bank = torch.randn(2 * layers, capacity, tokens, heads, dim, device='cuda', dtype=torch.bfloat16)
        frames = torch.tensor([0, 4, 2, 6], device='cuda')
        selected = torch.tensor([0, 2, 6, 7, 11, 13, 17, 18, 23], device='cuda', dtype=torch.int32)
        refs = [torch.randn(1, tokens, heads, dim, device='cuda', dtype=torch.bfloat16) for _ in range(2 * layers)]
        pointers = torch.tensor([ref.data_ptr() for ref in refs], device='cuda', dtype=torch.int64)
        output = torch.zeros(2 * layers, maximum, heads, dim, device='cuda', dtype=torch.bfloat16)
        rope = Rope3D(dim)
        frequency = torch.view_as_real(rope._grid_freqs(4, 2, 3, torch.device('cuda'))).contiguous()
        count = len(selected)
        elements = max(count * heads * dim // 2, tokens * heads * dim)
        _pack_history[(triton.cdiv(elements, 256), layers)](
            bank, output, pointers, frames, selected, frequency, count, capacity, tokens, heads, dim,
            layers, maximum, 256, enable_fp_fusion=False)
        for layer in range(layers):
            raw = bank[layer, frames].reshape(1, -1, heads, dim)
            expected = rope(raw, 4, 2, 3)[0, selected.long()]
            torch.testing.assert_close(output[layer, :count], expected, rtol=0, atol=0)
            expected_v = bank[layers + layer, frames].reshape(-1, heads, dim)[selected.long()]
            torch.testing.assert_close(output[layers + layer, :count], expected_v, rtol=0, atol=0)
            torch.testing.assert_close(output[layer, count + tokens:count + 2 * tokens], refs[layer][0], rtol=0, atol=0)

    def test_flash_graph_reads_updated_lengths_and_current_tokens(self):
        from parkour_demo.backend.packed_memory import PackedVisibilityMemory
        memory = PackedVisibilityMemory.__new__(PackedVisibilityMemory)
        memory.layers, memory.tokens, memory.head_shape, memory.max_key = 1, 8, (2, 32), 64
        memory.backend = 'flash'
        memory.record = 8 * 2 * 32
        memory.packed = torch.randn(2, 64, 2, 32, device='cuda', dtype=torch.bfloat16)
        memory.cu_query = torch.tensor([0, 8], device='cuda', dtype=torch.int32)
        memory.cu_key = torch.tensor([0, 40], device='cuda', dtype=torch.int32)
        query, key, value = [torch.randn(1, 8, 2, 32, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
        for _ in range(3):
            memory.attend(query, key, value, 0)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = memory.attend(query, key, value, 0)
        for length in (40, 32, 48):
            memory.cu_key[1] = length
            graph.replay()
            expected = F.scaled_dot_product_attention(query.transpose(1, 2),
                memory.packed[0, :length][None].transpose(1, 2),
                memory.packed[1, :length][None].transpose(1, 2)).transpose(1, 2)
            torch.testing.assert_close(output, expected, rtol=.02, atol=.002)
            start = length - 2 * memory.tokens
            torch.testing.assert_close(memory.packed[0, start:start + memory.tokens], key[0], rtol=0, atol=0)

    def test_native_rope_dimensions_and_all_twenty_slot_positions_are_exact(self):
        import triton
        from gamemaster.models.gamemaster_dit import Rope3D
        from parkour_demo.backend.packed_memory import _pack_history
        layers, capacity, tokens, heads, dim, maximum = 2, 4, 390, 2, 128, 8580
        bank = torch.randn(2 * layers, capacity, tokens, heads, dim, device='cuda', dtype=torch.bfloat16)
        frames = torch.arange(20, device='cuda') % capacity
        selected = torch.arange(20 * tokens, device='cuda', dtype=torch.int32)
        refs = [torch.randn(1, tokens, heads, dim, device='cuda', dtype=torch.bfloat16) for _ in range(2 * layers)]
        pointers = torch.tensor([ref.data_ptr() for ref in refs], device='cuda', dtype=torch.int64)
        output = torch.zeros(2 * layers, maximum, heads, dim, device='cuda', dtype=torch.bfloat16)
        rope = Rope3D(dim)
        frequency = torch.view_as_real(rope._grid_freqs(20, 15, 26, torch.device('cuda'))).contiguous()
        _pack_history[(triton.cdiv(len(selected) * heads * dim // 2, 2048), layers)](
            bank, output, pointers, frames, selected, frequency, len(selected), capacity, tokens, heads, dim,
            layers, maximum, 2048, enable_fp_fusion=False)
        for layer in range(layers):
            raw = bank[layer, frames].reshape(1, -1, heads, dim)
            expected = rope(raw, 20, 15, 26)[0]
            torch.testing.assert_close(output[layer, :len(selected)], expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
