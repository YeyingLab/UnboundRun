"""Map semantics, deterministic reconstruction and player-dialogue failure modes."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
import httpx
from pydantic import ValidationError

from parkour_demo.backend import courses, world_agent
from parkour_demo.backend.course_plan import MapPlan, compile_episode, load_plan, save_plan


def jump_plan(gap=3):
    return MapPlan(segments=[*[{'action': 'gap_jump', 'gap_m': gap} for _ in range(3)],
                             {'action': 'slide'}]).model_dump(exclude_none=True)


class MapGenerationTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {'PARKOUR_AGENT_PLAN_DIR': self.folder.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.folder.cleanup()

    def test_requested_sequence_and_width_are_real_geometry(self):
        from pk.episode import episode_seed
        from pk.world import build_course
        for gap in (2, 3):
            plan = jump_plan(gap)
            course = build_course(episode_seed(339040960, 0), plan['style'], plan=plan)
            actual_gaps = [abs(b.a - a.b) / 100 for a, b in zip(course.pieces, course.pieces[1:])]
            self.assertEqual(len(actual_gaps), 3)
            for actual in actual_gaps:
                self.assertAlmostEqual(actual, gap)
            self.assertTrue(all(piece.half == plan['roof_width_m'] * 50 for piece in course.pieces))
            episode = courses.make_native(339040960, 0, plan['style'], save_plan(plan))
            required = [s['label'] for s in episode['segments'] if s['label'] in ('gap_jump', 'slide', 'vault', 'climb')]
            self.assertEqual(required, ['gap_jump', 'gap_jump', 'gap_jump', 'slide'])
            self.assertFalse(episode['info']['validation']['physics_simulation'])

    def test_renderer_reconstructs_same_plan_after_cache_eviction(self):
        plan = jump_plan()
        plan_id = save_plan(plan)
        first = courses.make_native(42, 0, plan['style'], plan_id)
        packed = json.loads(gzip.decompress(courses.generate(42, 0, plan['style'], True, plan_id)))
        self.assertEqual(packed['plan_id'], plan_id)
        courses.native_episode.cache_clear()
        second = courses.native_episode(42, 0, plan['style'], plan_id)
        self.assertEqual(first, second)
        native = courses.native_episode(42, 0, plan['style'])
        self.assertNotEqual(first['prims'], native['prims'])

    def test_all_supported_actions_compile_into_motion(self):
        for action in ('run', 'gap_jump', 'long_jump', 'vault', 'slide', 'climb',
                       'wall_run', 'balance', 'turn_left', 'turn_right'):
            with self.subTest(action=action):
                plan = MapPlan(segments=[{'action': action}]).model_dump(exclude_none=True)
                result = courses.make_native(339040960, 0, plan['style'], save_plan(plan))
                self.assertGreater(result['steps'], 48)
                self.assertTrue(result['info']['validation']['finite_motion'])

    def test_plan_schema_and_storage_reject_bad_inputs(self):
        for data in ({'segments': []}, {'segments': [{'action': 'fly'}]},
                     {'segments': [{'action': 'slide', 'gap_m': 2}]},
                     {'segments': [{'action': 'gap_jump', 'gap_m': 6}]},
                     {'segments': [{'action': 'run'}], 'speed_m_s': float('nan')},
                     {'segments': [{'action': 'run'}], 'python': 'print(1)'}):
            with self.subTest(data=data), self.assertRaises(ValidationError):
                MapPlan.model_validate(data)
        with self.assertRaises(ValueError):
            load_plan('../../etc/passwd')
        plan_id = save_plan(jump_plan())
        self.assertEqual(plan_id, save_plan(load_plan(plan_id)))
        (Path(self.folder.name) / f'{plan_id}.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, '校验'):
            load_plan(plan_id)

    def test_unplanned_generator_keeps_original_reference_output(self):
        # Recorded from the original generator; checks RNG behavior and geometry.
        expected = json.loads((Path(__file__).parent / 'native_course_hashes.json').read_text())
        from dataclasses import asdict
        from pk.world import build_course
        for seed, digest in expected.items():
            raw = json.dumps(asdict(build_course(int(seed), 'mediterranean')), sort_keys=True, default=str)
            self.assertEqual(hashlib.sha256(raw.encode()).hexdigest(), digest)


class DialogueTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {'PARKOUR_AGENT_PLAN_DIR': self.folder.name})
        self.env.start()
        self.app = FastAPI()
        self.app.include_router(world_agent.router)

    async def asyncTearDown(self):
        self.env.stop()
        self.folder.cleanup()

    async def request(self, payload, handler):
        worker = world_agent.WorldAgent(lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(handler), **kw))
        async def compile_locally(plan, seed, index):
            episode = compile_episode(seed, index, plan)
            plan_id = save_plan(plan)
            episode['plan_id'] = plan_id
            return plan_id, episode
        with patch.object(world_agent, 'agent', worker), patch.object(courses, 'commit_plan', compile_locally):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url='http://test') as client:
                return await client.post('/api/agent/chat', json=payload)

    async def test_followup_receives_exact_previous_plan_and_only_commits_valid_result(self):
        before = save_plan(jump_plan(3))
        requests = []
        def handle(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={'reply': '已把计划中的跳距改为两米。', 'plan': jump_plan(2)})
        result = await self.request({'message': '跳距改为2米', 'plan_id': before}, handle)
        self.assertEqual(result.status_code, 200)
        after = result.json()['plan_id']
        self.assertNotEqual(before, after)
        self.assertEqual(requests[0]['current_plan'], jump_plan(3))
        self.assertEqual(load_plan(before), jump_plan(3))
        self.assertEqual(load_plan(after), jump_plan(2))
        self.assertTrue(result.json()['validation']['continuous_feet'])

    async def test_question_does_not_create_a_map(self):
        result = await self.request({'message': '支持什么动作？'}, lambda request: httpx.Response(
            200, json={'reply': '支持跨平台跳、滑铲等动作。', 'plan': None}))
        self.assertEqual(result.status_code, 200)
        self.assertIsNone(result.json()['plan_id'])
        self.assertEqual(list(Path(self.folder.name).glob('*.json')), [])

    async def test_bad_model_output_is_retried_and_never_applied(self):
        calls = []
        def handle(request):
            calls.append(json.loads(request.content))
            return httpx.Response(200, json={'reply': '飞过去', 'plan': {'segments': [{'action': 'fly'}]}})
        result = await self.request({'message': '飞起来'}, handle)
        self.assertEqual(result.status_code, 422)
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[1]['feedback'])
        self.assertEqual(list(Path(self.folder.name).glob('*.json')), [])

    async def test_offline_worker_and_missing_plan_are_explicit_errors(self):
        def offline(request):
            raise httpx.ConnectError('offline')
        result = await self.request({'message': '加个跳台'}, offline)
        self.assertEqual(result.status_code, 502)
        result = await self.request({'message': '修改', 'plan_id': 'a' * 24}, offline)
        self.assertEqual(result.status_code, 400)

    async def test_infeasible_geometry_is_not_published(self):
        plan = MapPlan(segments=[{'action': 'climb'}] * 12).model_dump(exclude_none=True)
        result = await self.request({'message': '连续攀爬'}, lambda request: httpx.Response(
            200, json={'reply': '连续攀爬。', 'plan': plan}))
        self.assertEqual(result.status_code, 422)
        self.assertEqual(list(Path(self.folder.name).glob('*.json')), [])

    async def test_geometry_feedback_can_repair_a_plan(self):
        calls = []
        bad_plan = MapPlan(segments=[{'action': 'climb'}] * 12).model_dump(exclude_none=True)
        def handle(request):
            calls.append(json.loads(request.content))
            return httpx.Response(200, json={'reply': '调整为可生成的路线。',
                                            'plan': bad_plan if len(calls) == 1 else jump_plan()})
        result = await self.request({'message': '设计路线'}, handle)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(len(calls), 2)
        self.assertIn('26 metres', calls[1]['feedback'])
        self.assertEqual(len(list(Path(self.folder.name).glob('*.json'))), 1)
        self.assertEqual(load_plan(result.json()['plan_id']), jump_plan())


if __name__ == '__main__':
    unittest.main()
