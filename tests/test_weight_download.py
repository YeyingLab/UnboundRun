import hashlib
from pathlib import Path
import tempfile
import unittest

from scripts.download_weights import select_files, verify


class WeightDownloadTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {'files': [
            {'path': f'stage{s}/{v}.safetensors', 'stage': s, 'variant': v}
            for s, variants in [(0, ['student']), (1, ['student']),
                                (2, ['student', 'ema']), (3, ['student', 'ema'])]
            for v in variants
        ] + [{'path': 'shared/vae.pth', 'role': 'shared_vae'},
             {'path': 'shared/text.pt', 'role': 'fixed_scene_prompt'}]}

    def test_default_and_final_ema_selection(self):
        selected = select_files(self.manifest, '3', 'preferred')
        self.assertEqual([e['path'] for e in selected],
                         ['stage3/student.safetensors', 'shared/vae.pth', 'shared/text.pt'])
        selected = select_files(self.manifest, '2', 'preferred')
        self.assertEqual(selected[0]['path'], 'stage2/ema.safetensors')
        self.assertEqual(len(select_files(self.manifest, 'all', 'all')), 8)
        self.assertEqual(len(select_files(self.manifest, 'all', 'preferred')), 6)
        with self.assertRaises(ValueError):
            select_files(self.manifest, '0', 'ema')

    def test_manifest_path_escape_rejected(self):
        for path in ('../weights.bin', '/tmp/weights.bin'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                select_files({'files': [{'path': path}]}, '3', 'preferred')

    def test_size_and_sha256_are_verified(self):
        data = b'test-model-bytes'
        entry = {'path': 'weights.bin', 'bytes': len(data),
                 'sha256': hashlib.sha256(data).hexdigest()}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / 'weights.bin'
            file.write_bytes(data)
            verify(root, [entry])
            file.write_bytes(b'x' * len(data))
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                verify(root, [entry])
            file.write_bytes(b'x')
            with self.assertRaisesRegex(ValueError, 'Size'):
                verify(root, [entry])
