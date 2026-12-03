"""Release interfaces: ordered geometry, session cleanup and raw engine buffers."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from unboundrun.geometry import rotation, validate_geometry
from unboundrun.memory import prepare_session, close_session, push, model_step


def geometry(marker=100):
    normals = np.zeros((4, 16, 16, 3), np.float32)
    normals[..., 0] = -1
    return dict(depth=np.full((4, 16, 16), marker, np.float32), normals=normals,
                ids=np.full((4, 16, 16), 2, np.uint8),
                cams=np.tile([0., 0., 0., 0., 0., 0., 80.], (4, 1)))


class SessionTests(unittest.TestCase):
    def test_session_cleanup_invalidates_previous_graph_pointers(self):
        events = []
        memory = SimpleNamespace(detach=lambda: events.append('detach'))
        engine = SimpleNamespace(_unboundrun_memory=memory, graph_cache={'a': object()},
            graph_banks={'b': object()}, graph_state=object(), close=lambda: events.append('close'))
        prepare_session(engine)
        self.assertIsNone(engine._unboundrun_memory)
        self.assertEqual(engine.graph_cache, {})
        self.assertEqual(engine.graph_banks, {})
        self.assertIsNone(engine.graph_state)
        engine._unboundrun_memory = memory
        close_session(engine)
        self.assertEqual(events, ['detach', 'detach', 'close'])

    def test_geometry_is_set_on_the_model_worker_before_generation(self):
        memory = SimpleNamespace(last_metrics={'readable_latents': 12.5})
        engine = SimpleNamespace(_unboundrun_memory=memory)
        seen = []
        def generate(value):
            seen.append((value, int(memory.current_geometry['depth'][0, 0, 0])))
            return value, {}
        engine.push = generate
        engine.model_step = generate
        _, timing = push(engine, 'a', geometry(100))
        model_step(engine, 'b', geometry(200))
        self.assertEqual(seen, [('a', 100), ('b', 200)])
        self.assertEqual(timing['readable_latents'], 12.5)
        with self.assertRaises(ValueError):
            push(engine, 'c')

    def test_camera_and_geometry_contract(self):
        r = rotation([0, 0, 0, 25, 71, 14, 80])
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        g = geometry()
        self.assertIs(validate_geometry(g), g)
        with self.assertRaises(ValueError):
            validate_geometry(dict(g, cams=g['cams'][:3]))
        with self.assertRaises(ValueError):
            validate_geometry(dict(g, ids=g['ids'][:3]))


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_single_gpu_session_honors_browser_binary_transport(self):
        from parkour_demo.backend import server
        from PIL import Image
        image = server.png_data(Image.new('RGB',(8,8)))
        messages = [{'type':'websocket.receive','text':json.dumps({'type':'poses','frames':[1]*4})},
                    {'type':'websocket.receive','text':'{"type":"stop"}'}]
        sent = []
        class Socket:
            async def accept(self):
                pass
            async def close(self):
                pass
            async def receive_json(self):
                return dict(type='start',profile='native',first_frame=image,condition=image,
                            transport='binary-images-v2',codec='webp')
            async def receive(self):
                return messages.pop(0)
            async def send_json(self,value):
                sent.append(value)
            async def send_bytes(self,value):
                sent.append(value)
        class Record:
            frames=0;id='test';closed=False
            def __init__(self,*args):
                pass
            def append(self,frames,pixels,timing=None):
                self.frames+=len(pixels)
            def finish(self,*args):
                self.closed=True
                return {'frames':self.frames}
        async def gpu(fn,*args,**kwargs):
            return fn(*args,**kwargs)
        async def render(*args,**kwargs):
            return np.zeros((4,8,8,3),np.uint8),geometry(),1.
        engine=SimpleNamespace(start=lambda *args:np.zeros((1,8,8,3),np.uint8),
                               close=lambda:None)
        with patch.multiple(server,engine=engine,state={'status':'ready'},PIPELINE=False,
             MEMORY_POLICY='reference',gpu=gpu,Recording=Record,render_frames=render,
             attach_memory=lambda *args:None,
             memory_push=lambda *args:(np.zeros((4,8,8,3),np.uint8),{})):
            await server.live(Socket())
        self.assertEqual(sent[0]['type'],'ready')
        self.assertIsInstance(sent[1],bytes)
        self.assertEqual(sent[1][:4],b'PKV2')
        self.assertEqual(sent[2]['type'],'complete')
        self.assertEqual(sent[2]['frames'],5)

    async def test_pipelined_blocks_keep_their_own_geometry_in_order(self):
        from parkour_demo.backend import server
        messages = [{'type': 'websocket.receive',
                     'text': json.dumps({'type': 'poses', 'frames': [i] * 4})} for i in (1, 2, 3)]
        messages.append({'type': 'websocket.receive', 'text': '{"type":"stop"}'})
        sent, seen = [], []
        class Socket:
            async def receive(self):
                return messages.pop(0)
            async def send_json(self, data):
                sent.append(data)
        class Record:
            frames = 1
            game = {}
            def append(self, frames, pixels, timing):
                self.frames += 4
            def finish(self):
                return {'frames': self.frames}
        def run_model(condition):
            seen.append((condition, int(mem.current_geometry['depth'][0, 0, 0])))
            mem.last_metrics = dict(bank_latents=condition + 1, cpu_archive_bytes=condition * 100)
            return np.zeros((4, 2, 2, 3), np.uint8), 1., condition
        mem = SimpleNamespace()
        engine = SimpleNamespace(_unboundrun_memory=mem,
            encode_step=lambda frames: (int(frames[0, 0, 0, 0]), 1.), model_step=run_model,
            decode_step=lambda x: (x, 1.))
        async def render(poses, size, with_geometry=False):
            await asyncio.sleep(0)
            return np.full((4, 2, 2, 3), poses[0], np.uint8), geometry(poses[0]), 1.
        pools = [ThreadPoolExecutor(1) for _ in range(4)]
        try:
            with patch.multiple(server, engine=engine, MEMORY_POLICY='reference',
                 executor=pools[0], encode_executor=pools[1], decode_executor=pools[2],
                 image_executor=pools[3], render_frames=render):
                await server.pipeline_live(Socket(), 'native', Record())
        finally:
            for pool in pools:
                pool.shutdown()
        self.assertEqual(seen, [(1, 1), (2, 2), (3, 3)])
        self.assertEqual([m['type'] for m in sent], ['chunk'] * 3 + ['complete'])
        self.assertEqual([m['start_frame'] for m in sent[:-1]], [1, 5, 9])
        self.assertEqual([m['metrics']['bank_latents'] for m in sent[:-1]], [2, 3, 4])
        self.assertEqual([m['metrics']['cpu_archive_bytes'] for m in sent[:-1]], [100, 200, 300])


class SoftwareGeometryTests(unittest.TestCase):
    def test_geometry_pass_preserves_rgb_and_camera_depth(self):
        try:
            from unboundrun.egl import devices
            if not any(d['software'] for d in devices()):
                self.skipTest('Mesa software EGL unavailable')
        except (OSError, RuntimeError) as exc:
            self.skipTest(str(exc))
        from parkour_demo.backend.whitebox import WorldRenderer
        episode = {'prims': [[0, 350, 0, 0, 100, 100, 100, 0, 0, 0, 3, 0]],
                   'dyn': [], 'steps': 10}
        chunk = {'seed': 1, 'index': 0, 'style': 'mediterranean',
                 'yaw': 0, 'offset': [0, 0, 0], 'step': 0}
        pose = {'cam': [0, 0, 0, 0, 0, 0, 80], 'chunks': [chunk]}
        with patch.dict(os.environ, {'PARKOUR_EGL_SOFTWARE': '1'}):
            renderer = WorldRenderer(episode_provider=lambda *args: episode)
        try:
            before = renderer.render(pose, (128, 80))
            g = renderer.render(pose, (64, 40), canvas_size=(128, 80), geometry_only=True)
            after = renderer.render(pose, (128, 80))
            np.testing.assert_array_equal(before, after)
            self.assertEqual(g['depth'].shape, (40, 64))
            self.assertEqual(int(g['ids'][20, 32]), 3)
            self.assertAlmostEqual(float(g['depth'][20, 32]), 300., places=2)
            np.testing.assert_allclose(g['normals'][20, 32], [-1, 0, 0], atol=1e-5)
            self.assertLess(g['cams'][6], 80)
        finally:
            renderer.close()

    def test_process_render_matches_native_geometry_and_releases_worker(self):
        try:
            from unboundrun.egl import devices
            if not any(d['software'] for d in devices()):
                self.skipTest('Mesa software EGL unavailable')
        except (OSError, RuntimeError) as exc:
            self.skipTest(str(exc))
        from unboundrun.render_worker import RenderWorker
        episode = {'prims': [[0, 350, 0, 0, 100, 100, 100, 0, 0, 0, 3, 0]],
                   'dyn': [], 'steps': 10}
        chunk = {'seed': 1, 'index': 0, 'style': 'mediterranean',
                 'yaw': 0, 'offset': [0, 0, 0], 'step': 0}
        pose = {'cam': [0, 0, 0, 0, 0, 0, 80], 'chunks': [chunk]}
        worker = RenderWorker(software=True, timeout=30.)
        try:
            frames, g, ms = worker.render([pose] * 4, (128, 80), True,
                {(1, 0, 'mediterranean', ''): episode})
            self.assertEqual(frames.shape, (4, 80, 128, 3))
            self.assertEqual(g['depth'].shape, (4, 40, 64))
            np.testing.assert_array_equal(g['ids'][:, 20, 32], [3] * 4)
            np.testing.assert_allclose(g['depth'][:, 20, 32], [300.] * 4, atol=.01)
            self.assertGreater(ms, 0.)
            self.assertTrue(worker.status()['software'])
            self.assertTrue(worker.status()['renderer'])
        finally:
            worker.close()
        self.assertIsNone(worker.status()['process_id'])


if __name__ == '__main__':
    unittest.main()
