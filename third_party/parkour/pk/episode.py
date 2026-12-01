"""Episode files: course primitives + 48 Hz state table, consumed by the UE player (ParkourCapture) and the renderer."""
import json
import math
import random

import numpy as np

from .world import MATS, build_course
from .motion import LABELS, ACTION_KEYS, simulate
from .dynamics import resolve
from .rig import JOINTS, Skeleton


def episode_seed(run_seed, k):
    return (run_seed * 7919 + k * 104729 + 17) % 2147483647


def body_for_run(run_seed):
    r = random.Random(run_seed * 31 + 11)
    return {'model': 'quinn' if r.random() < .45 else 'manny', 'scale': round(r.uniform(.92, 1.08), 4), 'skin': r.randint(0, 3)}


def make_episode(run_seed, k, body, skeleton=None, sim_hz=48, stride=3, style='generic'):
    skeleton = skeleton or Skeleton.load(body['model'])
    seed = episode_seed(run_seed, k)
    course = build_course(seed, style)
    state = simulate(course, skeleton, body['scale'], sim_hz, stride)
    dyn, score, records = resolve(course, state, sim_hz, seed)
    state['dyn'], state['score'], state['records'] = dyn, score, records
    return course, state


def to_json(k, run_seed, body, course, state, sim_hz=48):
    r = lambda a, d: np.round(np.asarray(a, float), d).ravel().tolist()
    segs = [{'move': s.move, 'label': s.label, 't0': round(s.t0, 4), 'dur': round(s.dur, 4), 'p0': [round(x, 2) for x in s.p0], 'p1': [round(x, 2) for x in s.p1],
             'yaw0': round(s.yaw0, 3), 'yaw1': round(s.yaw1, 3), 'speed': round(s.speed, 2), 'lane0': s.lane0, 'lane1': s.lane1} for s in course.segs]
    prims = [[sh] + [round(x, 2) for x in c] + [round(x, 2) for x in sz] + [round(x, 3) for x in rot] + [cls, m] for sh, c, sz, rot, cls, m in course.prims]
    return {'format': 'pk_episode_v3', 'episode': k, 'run_seed': run_seed, 'seed': course.seed, 'style': course.info.get('style'), 'sim_hz': sim_hz, 'steps': state['n'],
            'duration_s': round(state['n'] / sim_hz, 4), 'body': body, 'mats': MATS, 'prims': prims,
            'move_names': LABELS, 'joint_names': JOINTS, 'action_keys': ACTION_KEYS,
            'feet': r(state['feet'], 2), 'rot': r(state['rot'], 3), 'cam': r(state['cam'], 3), 'joints': r(state['joints'], 2),
            'move': state['move'].tolist(), 'phase': r(state['phase'], 3), 'speed': r(state['speed'], 1), 'actions': state['actions'].ravel().tolist(),
            'segments': segs, 'obstacles': course.obstacles, 'look': course.look, 'info': course.info,
            'lane': r(state['lane'], 3), 'score': state['score'].tolist(), 'dyn': state['dyn'], 'coins': course.coins,
            'events': [dict(ev, t=segs[ev['seg']]['t0']) if isinstance(ev.get('seg'), int) and ev['seg'] < len(segs) else ev for ev in course.events], 'dyn_events': state['records'], 'classes': {'1': 'ground', '2': 'roof', '3': 'building', '6': 'obstacle', '7': 'coin', '8': 'rock', '10': 'player'}}


def load(path):
    with open(path) as f:
        J = json.load(f)
    n, nj = J['steps'], len(J['joint_names'])
    J['feet'] = np.array(J['feet'], float).reshape(n, 3); J['rot'] = np.array(J['rot'], float).reshape(n, 3)
    J['cam'] = np.array(J['cam'], float).reshape(n, 7); J['joints'] = np.array(J['joints'], float).reshape(n, nj, 3)
    J['actions'] = np.array(J['actions'], np.uint8).reshape(n, -1)
    J.setdefault('dyn', [])
    return J
