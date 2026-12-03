"""Owned renderer processes recover from crashes and timeouts without CUDA."""
from concurrent.futures import ThreadPoolExecutor
import os
import threading
import time
import unittest

from unboundrun.render_worker import RenderWorker, RenderWorkerError


def fake_renderer(connection, options):
    """Spawn-compatible fault injection; never initializes EGL or CUDA."""
    try:
        while True:
            poses, size, geometry, episodes = connection.recv()
            action = poses[0]
            if action == 'crash' and not options['software']:
                os._exit(7)
            if action == 'hang' or (action == 'hang_gpu' and not options['software']):
                time.sleep(60)
            if action == 'invalid':
                connection.send(dict(ok=False, kind='ValueError', error='invalid pose'))
            else:
                connection.send(dict(ok=True, result=(options, poses, size, geometry, episodes),
                                     renderer='fake EGL'))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


class RenderWorkerTests(unittest.TestCase):
    def make_worker(self, **kwargs):
        worker = RenderWorker(target=fake_renderer, **kwargs)
        self.addCleanup(worker.close)
        return worker

    def test_reuses_process_and_sends_course_data_once(self):
        worker = self.make_worker()
        episodes = {(1, 0, 'test', ''): {'prims': []}}
        first = worker.render(['ok'], (64, 40), True, episodes)
        pid = worker.status()['process_id']
        second = worker.render(['again'], (64, 40), True, episodes)
        self.assertEqual(first[1:4], (['ok'], (64, 40), True))
        self.assertEqual(first[-1], episodes)
        self.assertEqual(second[-1], {})
        self.assertEqual(worker.status()['process_id'], pid)
        worker.close()
        self.assertIsNone(worker.status()['process_id'])
        with self.assertRaises(RenderWorkerError):
            worker.render(['ok'], (64, 40))

    def test_crash_recovers_in_software_and_resends_courses(self):
        worker = self.make_worker()
        episodes = {(1, 0, 'test', ''): {'prims': []}}
        worker.render(['ok'], (64, 40), episodes=episodes)
        result = worker.render(['crash'], (64, 40), episodes=episodes)
        self.assertTrue(result[0]['software'])
        self.assertEqual(result[-1], episodes)
        self.assertTrue(worker.status()['fallback_reason'])
        self.assertIsNone(worker.status()['gpu'])

    def test_timeout_reaps_owned_process_and_can_fallback(self):
        worker = self.make_worker(timeout=2.)
        worker.render(['ok'], (64, 40))
        start = time.monotonic()
        result = worker.render(['hang_gpu'], (64, 40))
        self.assertTrue(result[0]['software'])
        self.assertIn('timed out', worker.status()['fallback_reason'])
        self.assertLess(time.monotonic() - start, 8.)

    def test_disabled_fallback_and_failed_fallback_leave_no_worker(self):
        for options in ({'fallback': False}, {'software': True}, {}):
            with self.subTest(options=options):
                worker = self.make_worker(timeout=2., **options)
                worker.render(['ok'], (64, 40))
                with self.assertRaises(RenderWorkerError):
                    worker.render(['hang'], (64, 40))
                self.assertIsNone(worker.status()['process_id'])

    def test_bad_input_does_not_switch_backend_or_restart(self):
        worker = self.make_worker()
        worker.render(['ok'], (64, 40))
        pid = worker.status()['process_id']
        with self.assertRaisesRegex(ValueError, 'invalid pose'):
            worker.render(['invalid'], (64, 40))
        worker.render(['ok'], (64, 40))
        self.assertEqual(worker.status()['process_id'], pid)
        self.assertFalse(worker.status()['software'])

    def test_close_interrupts_inflight_render(self):
        worker = self.make_worker(timeout=30., fallback=False)
        worker.render(['ok'], (64, 40))
        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(worker.render, ['hang'], (64, 40))
            # The worker has already started; closure must not wait for timeout.
            threading.Event().wait(.1)
            worker.close()
            with self.assertRaises(RenderWorkerError):
                future.result(timeout=4.)


if __name__ == '__main__':
    unittest.main()
