"""Owned, restartable EGL worker; CUDA inference never shares its Python GIL."""
import logging
import multiprocessing
import os
import threading

log = logging.getLogger(__name__)


class RenderWorkerError(RuntimeError):
    pass


def render_worker(connection, options):
    os.environ['PARKOUR_EGL_SOFTWARE'] = '1' if options['software'] else '0'
    os.environ['PARKOUR_RENDER_GPU'] = str(options['gpu'])
    from parkour_demo.backend import whitebox
    try:
        while True:
            request = connection.recv()
            if request is None:
                return
            try:
                poses, size, with_geometry, episodes = request
                # Reuse courses already compiled by the controller, including
                # agent plans. Only newly encountered courses cross the pipe.
                from parkour_demo.backend.courses import episodes as cache
                cache.update(episodes)
                for pose in poses:
                    for chunk in pose['chunks']:
                        key = (int(chunk['seed']), int(chunk['index']), chunk['style'], chunk.get('plan_id', ''))
                        if key in cache:
                            cache.move_to_end(key)
                while len(cache) > 8:
                    cache.popitem(last=False)
                result = whitebox._render(poses, size, with_geometry)
                info = whitebox._renderer.ctx.info
                connection.send(dict(ok=True, result=result,
                    renderer=info.get('GL_RENDERER', 'unknown')))
            except Exception as error:
                connection.send(dict(ok=False, kind=type(error).__name__, error=str(error)))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        if whitebox._renderer is not None:
            whitebox._renderer.close()
        connection.close()


class RenderWorker:
    """Serialize small pose requests and bound waits for a private EGL process."""
    def __init__(self, *, software=False, gpu=0, timeout=30., fallback=True, target=render_worker):
        if timeout <= 0:
            raise ValueError('PARKOUR_EGL_TIMEOUT must be positive')
        self.software, self.gpu = software, gpu
        self.timeout, self.fallback = timeout, fallback
        self.target = target
        self.process = self.connection = None
        self.closed = False
        self.fallback_reason = self.renderer = None
        self.episode_keys = set()
        self._call_lock = threading.Lock()
        self._state_lock = threading.RLock()

    def _start(self):
        with self._state_lock:
            if self.closed:
                raise RenderWorkerError('EGL worker is closed')
            if self.process is not None and self.process.is_alive():
                return
            self._stop()
            context = multiprocessing.get_context('spawn')
            parent, child = context.Pipe()
            process = context.Process(target=self.target,
                args=(child, dict(software=self.software, gpu=self.gpu)), daemon=True)
            try:
                process.start()
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            self.connection, self.process = parent, process
            self.episode_keys.clear()

    def _stop(self):
        # Do not take _call_lock: close() must interrupt a blocked render.
        with self._state_lock:
            connection, process = self.connection, self.process
            self.connection = self.process = None
        if connection is not None:
            connection.close()
        if process is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
            if process.is_alive():
                log.error('EGL worker PID %s is still awaiting OS/driver termination', process.pid)
            else:
                process.close()

    def _exchange(self, poses, size, with_geometry, episodes):
        self._start()
        with self._state_lock:
            connection = self.connection
            if self.closed or connection is None:
                raise RenderWorkerError('EGL worker is closed')
        new_episodes = {key: value for key, value in episodes.items() if key not in self.episode_keys}
        try:
            connection.send((poses, size, with_geometry, new_episodes))
            if not connection.poll(self.timeout):
                raise RenderWorkerError(f'EGL render timed out after {self.timeout:g} seconds')
            message = connection.recv()
        except (EOFError, BrokenPipeError, OSError, TypeError, ValueError) as error:
            raise RenderWorkerError('EGL worker exited or its connection closed') from error
        if not message['ok']:
            if message.get('kind') in ('ValueError', 'KeyError', 'TypeError'):
                raise ValueError(message['error'])
            raise RenderWorkerError(message['error'])
        self.renderer = message.get('renderer')
        # The child retains its eight most recent courses. Forget inactive
        # keys so a later revisit will resend data after cache eviction.
        self.episode_keys = set(episodes)
        return message['result']

    def render(self, poses, size, with_geometry=False, episodes=None):
        with self._call_lock:
            try:
                return self._exchange(poses, size, with_geometry, episodes or {})
            except RenderWorkerError as error:
                self._stop()
                if self.closed or self.software or not self.fallback:
                    raise
                self.fallback_reason = str(error)
                self.software = True
                log.warning('GPU EGL unavailable; switching to software EGL: %s', error)
                try:
                    return self._exchange(poses, size, with_geometry, episodes or {})
                except RenderWorkerError:
                    self._stop()
                    raise

    def status(self):
        with self._state_lock:
            return dict(software=self.software, gpu=None if self.software else self.gpu,
                process_id=self.process.pid if self.process is not None else None,
                renderer=self.renderer, fallback_reason=self.fallback_reason)

    def close(self):
        self.closed = True
        self._stop()
