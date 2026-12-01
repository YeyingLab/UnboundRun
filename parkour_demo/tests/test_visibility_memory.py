"""Policy and visibility semantics, independent of model weights or CUDA."""
import unittest

import numpy as np
import torch

from parkour_demo.backend.visibility_memory import OnlineVisibility, select_history


class VisibilityMemoryTests(unittest.TestCase):
    def test_newer_views_break_retrieval_ties(self):
        visible = np.ones((30, 390), dtype=bool)
        frames, mask, retrieved = select_history(visible, 30)
        self.assertEqual(frames, list(range(11, 30)))
        self.assertEqual(set(retrieved), set(range(11, 26)))
        self.assertTrue(mask.all())

    def test_only_retrieved_surfaces_are_masked(self):
        visible = np.zeros((30, 4), dtype=bool)
        visible[2, :3] = True
        visible[4, :2] = True
        frames, mask, retrieved = select_history(visible, 30)
        self.assertEqual(set(retrieved), {2, 4})
        self.assertEqual(len(frames), 19)
        self.assertEqual(len(set(frames)), 19)
        np.testing.assert_array_equal(mask[frames.index(2)], [True, True, True, False])
        np.testing.assert_array_equal(mask[frames.index(4)], [True, True, False, False])
        for row, index in enumerate(frames):
            if index not in retrieved:
                self.assertTrue(mask[row].all())
        self.assertEqual(frames[-4:], [26, 27, 28, 29])

    def test_first_block_has_no_temporal_history(self):
        frames, mask, retrieved = select_history(np.zeros((1, 390), bool), 1)
        self.assertEqual(frames, [])
        self.assertEqual(mask.shape, (0, 390))
        self.assertEqual(retrieved, [])

    def test_occlusion_and_four_frame_union(self):
        torch.set_num_threads(2)
        controller = OnlineVisibility('cpu', token_grid=(1, 1))
        def plane(depth):
            normals = np.zeros((4, 16, 16, 3), np.float32)
            normals[..., 0] = -1
            return dict(depth=np.full((4, 16, 16), depth, np.float32),
                        ids=np.full((4, 16, 16), 2, np.uint8), normals=normals,
                        cams=np.tile([0., 0., 0., 0., 0., 0., 80.], (4, 1)))
        old = controller.upload(plane(100))
        for index in range(1, 6):
            controller.commit(index, old)
        current = plane(50)
        hidden = controller.visible(6, controller.upload(current))
        self.assertFalse(hidden[1].any())
        current['depth'][2] = 100
        union = controller.visible(6, controller.upload(current))
        self.assertTrue(union[1].all())

    def test_uncommitted_geometry_is_rejected(self):
        controller = OnlineVisibility('cpu', token_grid=(1, 1))
        with self.assertRaises(ValueError):
            controller.visible(3, {'depth': torch.ones(4, 16, 16)})


if __name__ == '__main__':
    unittest.main()
