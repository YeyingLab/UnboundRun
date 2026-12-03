"""Lossless history paging, independent of CUDA kernels and model weights."""
import unittest

import torch

from unboundrun.kv_cache import HistoryKVCache


class HistoryCacheTests(unittest.TestCase):
    def make_cache(self, capacity=20):
        return HistoryKVCache(torch.empty((4, capacity, 3, 2, 4), dtype=torch.bfloat16))

    def value(self, frame):
        # Distinct K/V layers and spatial values, all exactly representable.
        value = (torch.arange(96).reshape(4, 3, 2, 4) % 17 + frame % 127).to(torch.bfloat16)
        value[0, 0, 0, 0] = frame // 127
        return value

    def write(self, cache, frame):
        value = self.value(frame)
        cache.write(frame, lambda slot: cache.storage[:, slot].copy_(value))

    def test_long_history_keeps_fixed_storage_and_restores_old_frames_exactly(self):
        cache = self.make_cache()
        address, size = cache.storage.data_ptr(), cache.storage.numel()
        for frame in range(601):
            self.write(cache, frame)
            if frame >= 20:
                selected = [0] + list(range(frame - 18, frame + 1))
                slots = cache.ensure(selected)
                for logical, slot in zip(selected, slots):
                    self.assertTrue(torch.equal(cache.storage[:, slot], self.value(logical)))
        self.assertEqual((cache.storage.data_ptr(), cache.storage.numel()), (address, size))
        self.assertEqual(set(cache.resident) | cache.archive.keys(), set(range(601)))
        # Cross both former doubling boundaries and revisit non-recent history.
        selected = [512, 1, 256, 0, 599, 33, 600, 100, 257]
        slots = cache.ensure(selected)
        for frame, slot in zip(selected, slots):
            self.assertTrue(torch.equal(cache.storage[:, slot], self.value(frame)))
        self.assertLessEqual(len(cache.resident), 20)
        self.assertEqual(cache.archived_bytes, sum(v.numel() * v.element_size() for v in cache.archive.values()))

    def test_restore_protects_selected_resident_frames(self):
        cache = self.make_cache(3)
        for frame in range(5):
            self.write(cache, frame)
        # Frame 2 is the oldest resident and must survive while 0 is restored.
        slots = cache.ensure([0, 2, 4, 0])
        self.assertEqual(slots[0], slots[-1])
        self.assertEqual(set(cache.resident), {0, 2, 4})
        for frame, slot in zip([0, 2, 4, 0], slots):
            self.assertTrue(torch.equal(cache.storage[:, slot], self.value(frame)))
        original = cache.archive[0]
        cache.ensure([1, 2, 3])
        self.assertIs(cache.archive[0], original)

    def test_failed_commit_preserves_old_history_and_releases_slot(self):
        cache = self.make_cache(2)
        self.write(cache, 0)
        self.write(cache, 1)
        def fail(slot):
            cache.storage[:, slot].zero_()
            raise RuntimeError('failed write')
        with self.assertRaisesRegex(RuntimeError, 'failed write'):
            cache.write(2, fail)
        self.assertNotIn(2, cache.resident)
        slot = cache.ensure([0])[0]
        self.assertTrue(torch.equal(cache.storage[:, slot], self.value(0)))
        self.write(cache, 2)
        for frame in range(3):
            slot = cache.ensure([frame])[0]
            self.assertTrue(torch.equal(cache.storage[:, slot], self.value(frame)))

    def test_invalid_requests_do_not_evict_history(self):
        cache = self.make_cache(2)
        self.write(cache, 0)
        self.write(cache, 1)
        before = dict(cache.resident)
        for frames in ([0, 1, 2], [9]):
            with self.assertRaises(ValueError):
                cache.ensure(frames)
        with self.assertRaises(ValueError):
            self.write(cache, 0)
        self.assertEqual(dict(cache.resident), before)
        cache.clear()
        self.assertIsNone(cache.storage)
        self.assertFalse(cache.archive)


if __name__ == '__main__':
    unittest.main()
