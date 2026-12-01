"""Timeline -> per-step body / camera / joint states (48 Hz), shared by the UE player and the whitebox renderer."""
import math

import numpy as np

from .world import G, d2, smooth
from .world_base import LANE_W, left, lane_at, lane_slope
from .rig import JOINTS, Skeleton, leg_targets

LABELS = ['stand', 'run', 'turn', 'gap_jump', 'long_jump', 'drop', 'land', 'safety_roll', 'vault', 'slide', 'climb', 'wall_run', 'balance', 'look_around',
          'lane_left', 'lane_right', 'bridge']
LI = {n: i for i, n in enumerate(LABELS)}
ACTION_KEYS = ['w', 'a', 's', 'd', 'jump', 'crouch', 'sprint']


def rot_matrix(pitch, yaw, roll):
    """UE FRotator -> 3x3 whose rows are the rotated X, Y, Z axes (world = local @ M)."""
    p, y, r = math.radians(pitch), math.radians(yaw), math.radians(roll)
    SP, CP, SY, CY, SR, CR = math.sin(p), math.cos(p), math.sin(y), math.cos(y), math.sin(r), math.cos(r)
    return np.array([[CP * CY, CP * SY, SP],
                     [SR * SP * CY - CR * SY, SR * SP * SY + CR * CY, -SR * CP],
                     [-(CR * SP * CY + SR * SY), CY * SR - CR * SP * SY, CR * CP]])


def _lerp3(a, b, u):
    return np.array([a[i] + (b[i] - a[i]) * u for i in range(3)])


def evaluate(course, t, idx, step):
    """Raw targets at episode time t. idx: list with the current segment index (kept between calls)."""
    segs = course.segs
    while idx[0] < len(segs) - 1 and t >= segs[idx[0]].t0 + segs[idx[0]].dur:
        idx[0] += 1
    while idx[0] > 0 and t < segs[idx[0]].t0:
        idx[0] -= 1
    s = segs[idx[0]]
    tt = max(0.0, t - s.t0)
    u = min(max(tt / s.dur, 0.0), 1.0)
    D, L = d2(s.yaw0), 1j * d2(s.yaw0)
    o = dict(label=s.label, move=s.move, phase01=u, speed=s.speed, yaw=s.yaw0, lean=0.0, body_roll=0.0, cam_pitch=0.0, cam_roll=0.0, cam_yaw=0.0,
             arm_pump=0.0, arm_fwd=0.0, arm_up=0.0, arm_side=0.0, legs='stand', jump=False, crouch=False, sprint=False, moving=s.speed > 1, gait='run',
             key_a=False, key_d=False, lane=0.0)
    lf = u                     # lane-window parameter: distance fraction for runs, time fraction otherwise
    seg_len = math.hypot(s.p1[0] - s.p0[0], s.p1[1] - s.p0[1])

    def jog():
        o.update(arm_pump=.8, sprint=o['speed'] > 640, legs='run', gait='run')

    m = s.move
    if m == 'idle':
        o.update(feet=np.array(s.p0), cam_yaw=s.h * math.sin(2 * math.pi * u), moving=False, speed=0.0, legs='stand')
    elif m == 'run':
        V, ac = s.speed, max(s.acc, 1.0)
        ta, tb = abs(V - s.v0) / ac, abs(V - s.v1) / ac
        a1 = (V - s.v0) / ta if ta > 0 else 0.0
        a2 = (s.v1 - V) / tb if tb > 0 else 0.0
        din, tm = (s.v0 + V) * .5 * ta, max(0.0, s.dur - ta - tb)
        ln = math.hypot(s.p1[0] - s.p0[0], s.p1[1] - s.p0[1])
        if tt < ta:
            dd, vel = s.v0 * tt + .5 * a1 * tt * tt, s.v0 + a1 * tt
        elif tt < ta + tm:
            dd, vel = din + V * (tt - ta), V
        else:
            q = min(tt - ta - tm, tb)
            dd, vel = din + V * tm + V * q + .5 * a2 * q * q, V + a2 * q
        lf = min(max(dd / max(ln, 1), 0), 1)
        o['feet'] = _lerp3(s.p0, s.p1, lf)
        o['speed'] = vel
        jog()
        o.update(arm_fwd=.1, arm_up=-25.0, sprint=vel > 640, moving=vel > 5, arm_pump=.8 * min(max(vel / 400, 0), 1))
        if vel < 260:
            o.update(legs='walk', gait='walk')
    elif m == 'turn':
        a = 1 - u
        p0, c, p1 = np.array(s.p0), np.array(s.c), np.array(s.p1)
        o['feet'] = p0 * a * a + c * 2 * a * u + p1 * u * u
        dv = (c - p0) * 2 * a + (p1 - c) * 2 * u
        o['yaw'] = math.degrees(math.atan2(dv[1], dv[0]))
        jog(); o['cam_roll'] = s.side * 3 * math.sin(math.pi * u)
    elif m == 'air':
        p = _lerp3(s.p0, s.p1, u); p[2] = s.p0[2] + s.v0 * tt - .5 * G * tt * tt
        o.update(feet=p, arm_fwd=.75, arm_up=10 + 15 * u, cam_pitch=-6 - 14 * u, jump=tt < step, legs='air')
    elif m == 'land':
        o.update(feet=_lerp3(s.p0, s.p1, u), arm_fwd=.45, arm_up=-30.0, cam_pitch=-8 * math.sin(math.pi * u), legs='land')
    elif m == 'roll':
        o.update(feet=_lerp3(s.p0, s.p1, u), crouch=True, arm_fwd=.8, arm_up=-40.0, cam_pitch=-68 * math.sin(math.pi * u), lean=-22 * math.sin(math.pi * u), legs='roll')
    elif m == 'vault':
        uc = min(max((u - s.v0) / max(.05, s.v1 - s.v0), 0), 1)
        p = _lerp3(s.p0, s.p1, u); p[2] = s.p0[2] + .62 * (s.h + 25) * math.sin(math.pi * uc) ** 2
        look = math.sin(math.pi * min(max((u - s.v0 * .4) / max(.05, s.v1 - s.v0 * .4), 0), 1))
        o.update(feet=p, arm_fwd=look, arm_up=-5.0, lean=-25 * math.sin(math.pi * uc), cam_pitch=-26 * look, jump=tt < step,
                 legs='vault' if math.sin(math.pi * uc) > .3 else 'run')
    elif m == 'slide':
        env = smooth(u / .3) * smooth((1 - u) / .3)
        o.update(feet=_lerp3(s.p0, s.p1, u), lean=64 * env, crouch=True, arm_fwd=.5 * env, arm_up=-55.0, cam_pitch=10 * env, arm_pump=.3 * (1 - env),
                 legs='slide' if env > .3 else 'run')
    elif m == 'climb':
        p0, cw, p1 = complex(s.p0[0], s.p0[1]), complex(s.c[0], s.c[1]), complex(s.p1[0], s.p1[1])
        over = cw + D * 118
        if u < .18:
            q = u / .18; xy = p0 + (cw - p0) * q; z = s.p0[2] + 40 * math.sin(math.pi * .5 * q)
            o.update(arm_fwd=q, arm_up=40 * q, cam_pitch=8 * q, legs='air')
        elif u < .55:
            q = (u - .18) / .37; xy = cw; z = s.p0[2] + 40 + (s.h - 130) * smooth(q)
            o.update(arm_fwd=1.0, arm_up=32 - 72 * smooth(q), cam_pitch=12 * math.sin(math.pi * q) + 4, legs='hang')
        elif u < .85:
            q = (u - .55) / .30; xy = cw + (over - cw) * smooth(q); z = s.p0[2] + s.h - 90 + 90 * smooth(q)
            o.update(arm_fwd=1 - .5 * q, arm_up=-40 - 30 * q, cam_pitch=-30 * math.sin(math.pi * q), legs='mantle')
        else:
            q = (u - .85) / .15; xy = over + (p1 - over) * q; z = s.p0[2] + s.h
            jog(); o['arm_pump'] = .3 * q
        o.update(feet=np.array([xy.real, xy.imag, z]), jump=tt < step, speed=s.speed)
    elif m == 'wall_run':
        p = _lerp3(s.p0, s.p1, u); off = L * s.side * s.v0 * math.sin(math.pi * u)
        p[0] += off.real; p[1] += off.imag; p[2] = s.p0[2] + (s.p1[2] - s.p0[2]) * u + s.h * math.sin(math.pi * u)
        o['feet'] = p
        jog()
        o.update(arm_fwd=.35, arm_up=-10.0, cam_roll=-s.side * 10 * math.sin(math.pi * u), body_roll=-s.side * 10 * math.sin(math.pi * u), jump=tt < step)
    elif m == 'balance':
        r = 2.5 * math.sin(2 * math.pi * .7 * tt)
        o.update(feet=_lerp3(s.p0, s.p1, u), legs='walk', gait='walk', arm_side=1.0, cam_pitch=-22.0, cam_roll=r, body_roll=r)
    # lanes: lateral offset from the course centre line (+ = runner's right); a lane change also turns the body a little
    # toward the new lane, banks it, and holds A / D during the first part of the move
    ln_ = lane_at(s, lf); sl = lane_slope(s, lf)
    o['lane'] = ln_
    if ln_ != 0.0 or sl != 0.0:
        off = left(o['yaw']) * (ln_ * LANE_W)
        o['feet'] = np.asarray(o['feet'], float) + np.array([off.real, off.imag, 0.0])
        if sl != 0.0:
            dlat = sl * LANE_W / max(seg_len * (1.1 if m == 'turn' else 1.0), 1.0)
            ang = math.degrees(math.atan(dlat))
            o['yaw'] += .45 * ang
            o['body_roll'] += .16 * ang; o['cam_roll'] += .10 * ang
            q = (lf - s.lu0) / max(1e-6, s.lu1 - s.lu0)
            if q < .5:
                o['key_d' if s.lane1 > s.lane0 else 'key_a'] = True
    return o


def simulate(course, skeleton, scale=1.0, sim_hz=48, stride=3):
    """Returns dict of per-step numpy arrays for one episode."""
    dt = 1.0 / sim_hz
    n = int(math.floor(course.duration * sim_hz)) + 1
    look = course.look
    step = dt * stride * 1.01
    idx = [0]
    feet, rot, cam, joints = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 7)), np.zeros((n, len(JOINTS), 3))
    eye_world = np.zeros((n, 3))
    move, phase01, speed = np.zeros(n, np.int32), np.zeros(n), np.zeros(n)
    lanes, segi = np.zeros(n), np.zeros(n, np.int32)
    act = np.zeros((n, 7), np.uint8)
    gait = 0.0
    sm = None
    rig_keys = ['arm_pump', 'arm_fwd', 'arm_up', 'arm_side', 'leg_th_l', 'leg_kn_l', 'leg_th_r', 'leg_kn_r']
    rig_sm = None
    a_rig = 1 - math.exp(-dt / .08)
    a_cam = 1 - math.exp(-dt / .07)
    for k in range(n):
        t = k * dt
        o = evaluate(course, t, idx, step)
        # gait clock (cycles / s grow with speed)
        f = min(max(o['speed'] / 430.0, .85), 1.75) if o['gait'] == 'run' else min(max(o['speed'] / 220.0, .6), 1.2)
        if o['moving']:
            gait += 2 * math.pi * f * dt
        tgt = {'arm_pump': o['arm_pump'], 'arm_fwd': o['arm_fwd'], 'arm_up': o['arm_up'], 'arm_side': o['arm_side']}
        tgt.update(leg_targets(o['legs'] if o['moving'] or o['legs'] != 'run' else 'stand', gait))
        if rig_sm is None:
            rig_sm = dict(tgt)
        else:
            for key in rig_keys:
                rig_sm[key] += a_rig * (tgt[key] - rig_sm[key])
        pose = dict(rig_sm); pose['phase'] = gait
        Jb = skeleton.pose(pose, scale)
        R = rot_matrix(o['lean'], o['yaw'], o['body_roll'])
        fpos = np.asarray(o['feet'], float)
        # camera: eye on the head + look noise, exponentially smoothed
        bob_amp = min(o['speed'] / 600.0, 1.2) if o['moving'] else 0.0
        eye_b = skeleton.head * scale + np.array([look['eye_fwd'], 1.2 * bob_amp * math.sin(gait), 3.0 + 2.5 * bob_amp * math.sin(2 * gait)])
        eye = fpos + eye_b @ R
        ly = look['a1'] * math.sin(look['w1'] * t + look['p1']) + look['a2'] * math.sin(look['w2'] * t + look['p2'])
        lp = look['pitch_a'] * math.sin(.8 * t + look['p2'])
        ty = o['yaw'] + o['cam_yaw'] + ly
        tp = min(max(look['base_pitch'] + o['cam_pitch'] + lp, -80.0), 60.0)
        tr = o['cam_roll'] + o['body_roll'] * .5
        if sm is None:
            sm = [ty, tp, tr]
        else:
            sm[0] += a_cam * (((ty - sm[0] + 180) % 360) - 180)
            sm[1] += a_cam * (tp - sm[1]); sm[2] += a_cam * (tr - sm[2])
            sm[0] = ((sm[0] + 180) % 360) - 180
        feet[k] = fpos; rot[k] = (o['lean'], o['yaw'], o['body_roll'])
        cam[k] = (eye[0], eye[1], eye[2], sm[1], sm[0], sm[2], look['fov'])
        joints[k] = Jb; eye_world[k] = eye
        move[k] = LI.get(o['label'], 1); phase01[k] = o['phase01']; speed[k] = o['speed']
        act[k] = (1 if o['moving'] else 0, 1 if o['key_a'] else 0, 0, 1 if o['key_d'] else 0, 1 if o['jump'] else 0, 1 if o['crouch'] else 0, 1 if o['sprint'] else 0)
        lanes[k] = o['lane']; segi[k] = idx[0]
    return {'n': n, 'feet': feet, 'rot': rot, 'cam': cam, 'joints': joints, 'move': move, 'phase': phase01, 'speed': speed, 'actions': act,
            'lane': lanes, 'seg': segi}


def joints_world(state, k):
    R = rot_matrix(*state['rot'][k])
    return state['feet'][k] + state['joints'][k] @ R
