"""Dynamic primitives: coins (spin, collected when the runner passes through), falling rocks (+ debris) and collapsing
towers (+ debris). The course builder only describes them; their timing is resolved here against the simulated run
(e.g. "the rock lands 1.1 s before the runner reaches it"), after which they are plain per-step key frames.

Export format (episode 'dyn' list, steps at the simulation rate), evaluated identically by the renderer and UE:
  {'i': prim index, 'k': [[step, cx, cy, cz, pitch, yaw, roll, sx, sy, sz], ...], 'spin': deg per step (added to yaw),
   'v': [first visible step, first hidden step or -1]}
Between key frames every component is interpolated linearly (angles are unwrapped when the keys are written); before the
first / after the last key the end key holds.
"""
import math

import numpy as np

from .world_base import G, CLS_COIN, d2
from .motion import rot_matrix


def mat_to_rot(M):
    """3x3 with rows = images of the local X, Y, Z axes (as motion.rot_matrix) -> UE rotator (pitch, yaw, roll) degrees."""
    X, Y, Z = M[0], M[1], M[2]
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, X[2]))))
    yaw = math.degrees(math.atan2(X[1], X[0]))
    roll = math.degrees(math.atan2(-Y[2], Z[2]))
    return pitch, yaw, roll


def axis_angle(axis, deg):
    a = np.asarray(axis, float); a = a / max(np.linalg.norm(a), 1e-9)
    t = math.radians(deg); c, s = math.cos(t), math.sin(t)
    x, y, z = a
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def _unwrap(keys):
    """Make pitch / yaw / roll continuous across consecutive keys (no 359 -> 1 jumps)."""
    for i in range(1, len(keys)):
        for j in (4, 5, 6):
            d = keys[i][j] - keys[i - 1][j]
            keys[i][j] -= 360.0 * round(d / 360.0)
    return keys


def _key(step, c, rot, size):
    return [int(step), round(float(c[0]), 2), round(float(c[1]), 2), round(float(c[2]), 2),
            round(float(rot[0]), 3), round(float(rot[1]), 3), round(float(rot[2]), 3),
            round(float(size[0]), 2), round(float(size[1]), 2), round(float(size[2]), 2)]


def arrival_step(state, ref, after=0):
    """Step at which the runner passes closest to the reference point (xy): the first pass within 4 m after `after`."""
    feet = state['feet']
    d = np.hypot(feet[after:, 0] - ref[0], feet[after:, 1] - ref[1])
    near = np.nonzero(d < 400.0)[0]
    if len(near) == 0:
        return after + int(np.argmin(d))
    j = near[0]
    while j + 1 < len(d) and d[j + 1] <= d[j]:
        j += 1
    return after + int(j)


def _debris(prims, ids, origin, z_floor, s0, hz, R, spread=1.0, up=(250, 520), out_dir=None, life=None):
    """Ballistic chunks from `origin` starting at step s0, one bounce, then resting on z_floor."""
    out = []
    for i in ids:
        size = prims[i][2]
        ang = R.uniform(0, 2 * math.pi) if out_dir is None else out_dir + R.uniform(-1.1, 1.1)
        vh = R.uniform(120, 420) * spread; vz = R.uniform(*up)
        vx, vy = vh * math.cos(ang), vh * math.sin(ang)
        z0 = origin[2]; rest = z_floor + size[2] * .5
        axis = (R.uniform(-1, 1), R.uniform(-1, 1), R.uniform(-1, 1)); w = R.uniform(400, 900)
        keys = []
        x, y, z, t, bounced = origin[0], origin[1], z0, 0.0, False
        dt = 2.0 / hz
        M0 = rot_matrix(R.uniform(-30, 30), R.uniform(-180, 180), R.uniform(-30, 30))
        step = s0
        while True:
            M = axis_angle(axis, w * t) @ M0.T
            keys.append(_key(step, (x, y, z), mat_to_rot(M.T), size))
            if t > 3.0:
                break
            t += dt; step += 2
            x += vx * dt; y += vy * dt; vz -= G * dt; z += vz * dt
            if z <= rest:
                z = rest
                if not bounced and abs(vz) > 150:
                    vz = -vz * .3; vx *= .5; vy *= .5; bounced = True
                else:
                    keys.append(_key(step, (x, y, z), mat_to_rot((axis_angle(axis, w * t) @ M0.T).T), size))
                    break
        out.append({'i': i, 'k': _unwrap(keys), 'spin': 0.0, 'v': [s0, -1 if life is None else s0 + life]})
    return out


def resolve(course, state, sim_hz=48, seed=0):
    """-> (dyn export list, per-step coin score, list of event records). Also adds camera shake to state['cam']."""
    import random
    R = random.Random(seed * 13 + 5)
    prims = course.prims
    n = state['n']
    dyn, records = [], []
    shakes = []  # (step, amplitude deg)
    hz = float(sim_hz)
    feet = state['feet']
    after = 0
    for d in course.dyn:
        if d['kind'] == 'rock':
            arr = arrival_step(state, d['ref'], after); after = max(after, arr - int(2 * hz))
            tau = arr - int(round(d['lead'] * hz))
            tau = max(tau, int(1.2 * hz))
            i = d['prim']; c_rest = np.array(d['rest'], float)
            h = d['drop_h']; tf = math.sqrt(2 * h / G)
            s_start = max(0, tau - int(round(tf * hz)))
            axis, wdeg = d['spin'], d['spin_deg']
            M_rest = rot_matrix(*d['rest_rot'])
            parts = d.get('parts') or [(i, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))]
            frames = []   # (step, rock centre, rock rotation rows)
            for st in range(s_start, tau + 1, 2):
                t = (st - s_start) / hz
                q = 1 - (st - s_start) / max(1, tau - s_start)
                z = c_rest[2] + max(0.0, h - .5 * G * t * t)
                c = np.array((c_rest[0] + d['drift'][0] * q, c_rest[1] + d['drift'][1] * q, z))
                M = (axis_angle(axis, -wdeg * (tau - st) / hz) @ M_rest.T).T
                frames.append((st, c, M))
            for st in range(tau + 2, tau + int(.45 * hz), 2):
                t = (st - tau) / hz
                z = c_rest[2] + 32 * math.exp(-t / .12) * abs(math.sin(math.pi * t / .2))
                frames.append((st, np.array((c_rest[0], c_rest[1], z)), M_rest))
            frames.append((tau + int(.45 * hz), c_rest, M_rest))
            for pi_, off, lr in parts:
                Ml = rot_matrix(*lr); ps = prims[pi_][2]
                keys = [_key(st, c + np.asarray(off) @ M, mat_to_rot(Ml @ M), ps) for st, c, M in frames]
                dyn.append({'i': pi_, 'k': _unwrap(keys), 'spin': 0.0, 'v': [s_start, -1]})
            dyn.extend(_debris(prims, d['debris'], (c_rest[0], c_rest[1], d['roof_z'] + 25), d['roof_z'], tau, hz, R, spread=1.0))
            shakes.append((tau, 2.6))
            records.append({'type': 'rock_impact', 'step': tau, 'drop_start': s_start, 'prim': i})
        elif d['kind'] == 'tower':
            arr = arrival_step(state, d['ref'], after); after = max(after, arr - int(2 * hz))
            tau = arr - int(round(d['lead'] * hz))
            Tf = d['Tf']
            tau = max(tau, int((Tf + 1.4) * hz))
            i = d['prim']
            H = np.array(d['hinge'], float); Db = d2(d['yb']); Dv3 = np.array([Db.real, Db.imag, 0.0])
            u = -Dv3; up = np.array([0.0, 0.0, 1.0]); w = np.cross(up, u)
            L, wd, tt = d['L'], d['w'], d['t']
            size = (L, wd, tt)

            def pose(phi_deg):
                ph = math.radians(phi_deg)
                a = up * math.cos(ph) + u * math.sin(ph)
                b = -u * math.cos(ph) + up * math.sin(ph)
                M = np.stack([a, w, b])
                if np.linalg.det(M) < 0:
                    M = np.stack([a, -w, b])
                c = H + a * (L * .5) + b * (tt * .5)
                return c, mat_to_rot(M)
            s_f0 = tau - int(round(Tf * hz)); s_w0 = s_f0 - int(.55 * hz)
            keys = []
            for st in range(0, s_w0 + 1, max(1, s_w0)):
                c, r = pose(0.0); keys.append(_key(st, c, r, size))
            for st in range(s_w0 + 2, s_f0, 2):
                q = (st - s_w0) / max(1, s_f0 - s_w0)
                c, r = pose(2.2 * math.sin(2 * math.pi * 3.2 * q) * q); keys.append(_key(st, c, r, size))
            for st in range(s_f0, tau + 1, 2):
                q = (st - s_f0) / max(1, tau - s_f0)
                c, r = pose(90.0 * q ** 2.1); keys.append(_key(st, c, r, size))
            for st in range(tau + 2, tau + int(.5 * hz), 2):
                t = (st - tau) / hz
                c, r = pose(90.0 - 3.5 * math.exp(-t / .1) * abs(math.sin(math.pi * t / .12))); keys.append(_key(st, c, r, size))
            c, r = pose(90.0); keys.append(_key(tau + int(.5 * hz), c, r, size))
            dyn.append({'i': i, 'k': _unwrap(keys), 'spin': 0.0, 'v': [0, -1]})
            far = H + u * (L - 60)
            half_d = d['debris'][:len(d['debris']) // 2]; rest_d = d['debris'][len(d['debris']) // 2:]
            yb_r = math.radians(d['yb'])
            dyn.extend(_debris(prims, half_d, (H[0], H[1], d['roof_z'] + 30), d['roof_z'], s_f0 + int(.15 * hz), hz, R, spread=.6, up=(120, 300)))
            dyn.extend(_debris(prims, rest_d, (far[0], far[1], d['roof_z'] + 30), d['roof_z'], tau, hz, R, spread=1.0, up=(200, 450),
                               out_dir=yb_r + math.pi))
            shakes.append((tau, 3.2))
            records.append({'type': 'tower_fall', 'step': tau, 'fall_start': s_f0, 'prim': i})
    # coins: spin, collected when the body passes through (shrink + rise over 6 steps, then gone)
    body = feet + np.array([0.0, 0.0, 95.0])
    score = np.zeros(n, np.int32)
    collected = []
    for i in course.coins:
        c = np.array(prims[i][1], float)
        dd = np.linalg.norm(body - c[None, :], axis=1)
        hit = np.nonzero(dd < 72.0)[0]
        spin = 220.0 / hz
        phase = R.uniform(0, 360)
        r0 = (0.0, prims[i][3][1] + phase, 90.0)
        size = prims[i][2]
        if len(hit):
            kc = int(hit[0]); collected.append(kc)
            keys = [_key(0, c, r0, size), _key(kc, c, r0, size),
                    _key(kc + 6, (c[0], c[1], c[2] + 38), (0.0, r0[1] + 540.0 - spin * 6, 90.0), (size[0] * .15, size[1] * .15, size[2] * .15))]
            dyn.append({'i': i, 'k': keys, 'spin': spin, 'v': [0, kc + 6]})
        else:
            dyn.append({'i': i, 'k': [_key(0, c, r0, size)], 'spin': spin, 'v': [0, -1]})
    for kc in collected:
        score[kc:] += 1
    if collected:
        records.append({'type': 'coins', 'collected': len(collected), 'total': len(course.coins)})
    # camera shake on impacts (decaying 13 Hz jolt, scaled by distance to the runner)
    cam = state['cam']
    for s0, amp in shakes:
        for k in range(max(0, s0), min(n, s0 + int(.5 * hz))):
            t = (k - s0) / hz
            dist = 0.0
            a = amp * math.exp(-t / .16)
            cam[k, 3] += a * math.sin(2 * math.pi * 13 * t)
            cam[k, 5] += .6 * a * math.sin(2 * math.pi * 9 * t + 1.3)
    dyn.sort(key=lambda e: e['i'])
    return dyn, score, records


def eval_dyn(entry, step):
    """-> (center, rotator, size) of a dynamic prim at `step`, or None when hidden."""
    v0, v1 = entry['v']
    if step < v0 or (v1 >= 0 and step >= v1):
        return None
    K = entry['k']
    if step <= K[0][0]:
        a = K[0]; b = a; u = 0.0
    elif step >= K[-1][0]:
        a = K[-1]; b = a; u = 0.0
    else:
        j = 1
        while K[j][0] < step:
            j += 1
        a, b = K[j - 1], K[j]
        u = (step - a[0]) / max(1, b[0] - a[0])
    v = [a[q] + (b[q] - a[q]) * u for q in range(1, 10)]
    rot = (v[3], v[4] + entry['spin'] * step, v[5])
    return (v[0], v[1], v[2]), rot, (v[6], v[7], v[8])


def dyn_prims_at(prims, dyn, step):
    """Dynamic primitives (shape, c, s, rot, cls, mat) visible at `step`."""
    out = []
    for e in dyn:
        r = eval_dyn(e, step)
        if r is None:
            continue
        p = prims[e['i']]
        out.append((p[0], r[0], r[2], r[1], p[4], p[5]))
    return out
