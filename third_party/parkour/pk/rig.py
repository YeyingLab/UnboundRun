"""Procedural first-person body: forward kinematics of arms / legs on the mannequin's reference skeleton.

Body space: origin at the feet, X forward, Y right, Z up (UE axes, cm). The skeleton file (skeleton_mannequin.json)
is the UE reference pose dumped once with -ParkourDumpSkeleton; UE then aims its limb bones onto exactly these joints,
so the RGB mannequin and the capsule whitebox share one pose. Torso / clavicles stay in the reference pose.
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
JOINTS = ['pelvis', 'spine', 'neck', 'head',
          'shoulder_l', 'elbow_l', 'wrist_l', 'knuckle_l', 'shoulder_r', 'elbow_r', 'wrist_r', 'knuckle_r',
          'hip_l', 'knee_l', 'ankle_l', 'ball_l', 'hip_r', 'knee_r', 'ankle_r', 'ball_r', 'fingertip_l', 'fingertip_r']
JI = {n: i for i, n in enumerate(JOINTS)}
# capsules drawn in the whitebox: (joint a, joint b, radius cm at scale 1). The head is not drawn (the camera is inside it).
CAPSULES = [('pelvis', 'spine', 15.0), ('spine', 'neck', 12.0), ('shoulder_l', 'shoulder_r', 7.0),
            ('shoulder_l', 'elbow_l', 5.0), ('elbow_l', 'wrist_l', 3.8), ('wrist_l', 'fingertip_l', 3.4),
            ('shoulder_r', 'elbow_r', 5.0), ('elbow_r', 'wrist_r', 3.8), ('wrist_r', 'fingertip_r', 3.4),
            ('hip_l', 'hip_r', 9.0),
            ('hip_l', 'knee_l', 7.5), ('knee_l', 'ankle_l', 5.5), ('ankle_l', 'ball_l', 4.5),
            ('hip_r', 'knee_r', 7.5), ('knee_r', 'ankle_r', 5.5), ('ankle_r', 'ball_r', 4.5)]
F = np.array([1.0, 0.0, 0.0])
U = np.array([0.0, 0.0, 1.0])


def norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def lerpn(a, b, w):
    w = min(max(w, 0.0), 1.0)
    return norm(a * (1 - w) + b * w)


def elev(deg, side, spread):
    r = math.radians(deg)
    return F * math.cos(r) + U * math.sin(r) + side * spread


class Skeleton:
    def __init__(self, bones):
        g = lambda n: np.array(bones[n], float)
        self.pelvis, self.spine, self.neck, self.head = g('pelvis'), g('spine_03'), g('neck_01'), g('head')
        self.sh = {k: g('upperarm_' + k) for k in 'lr'}
        self.hip = {k: g('thigh_' + k) for k in 'lr'}
        d = lambda a, b: float(np.linalg.norm(g(a) - g(b)))
        self.lu = {k: d('lowerarm_' + k, 'upperarm_' + k) for k in 'lr'}
        self.lf = {k: d('hand_' + k, 'lowerarm_' + k) for k in 'lr'}
        self.lh = {k: d('middle_01_' + k, 'hand_' + k) for k in 'lr'}
        self.lt = {k: d('calf_' + k, 'thigh_' + k) for k in 'lr'}
        self.ls = {k: d('foot_' + k, 'calf_' + k) for k in 'lr'}
        self.lfo = {k: d('ball_' + k, 'foot_' + k) for k in 'lr'}
        out = self.sh['l'] - self.sh['r']; out[2] = 0
        self.side = {'l': norm(out), 'r': -norm(out)}

    @staticmethod
    def load(model='manny', path=None):
        path = path or os.path.join(HERE, 'skeleton_mannequin.json')
        with open(path) as f:
            data = json.load(f)
        return Skeleton(data[model]['bones'])

    def pose(self, p, scale=1.0):
        """p: dict with arm_pump, arm_fwd, arm_up, arm_side, phase (rad), leg_th_l/r, leg_kn_l/r (deg).
        Returns (20, 3) body-space joint positions (cm, scaled)."""
        s = scale
        J = np.zeros((len(JOINTS), 3))
        J[JI['pelvis']], J[JI['spine']], J[JI['neck']], J[JI['head']] = self.pelvis * s, self.spine * s, self.neck * s, self.head * s
        for k in 'lr':
            side = self.side[k]
            ph = p['phase'] + (0.0 if k == 'l' else math.pi)
            up = norm(F * .12 + side * .14 - U)
            fo = norm(F * .55 + side * .04 - U * .85)
            if p['arm_pump'] > 1e-3:
                e = -38.0 + 28.0 * math.sin(ph)
                up = lerpn(up, norm(elev(e, side, .32)), p['arm_pump'])
                fo = lerpn(fo, norm(elev(e + 78.0, side, .05)), p['arm_pump'])
            if p['arm_fwd'] > 1e-3:
                up = lerpn(up, norm(elev(p['arm_up'], side, .22)), p['arm_fwd'])
                fo = lerpn(fo, norm(elev(p['arm_up'] + 18.0, side, .08)), p['arm_fwd'] * .9)
            if p['arm_side'] > 1e-3:
                up = lerpn(up, norm(side + U * .12 + F * .18), p['arm_side'])
                fo = lerpn(fo, norm(side + U * .22 + F * .25), p['arm_side'])
            sh = self.sh[k] * s
            el = sh + up * self.lu[k] * s
            wr = el + fo * self.lf[k] * s
            hd = norm(fo + U * .08 - side * .12)
            kn_ = wr + hd * self.lh[k] * s
            J[JI['shoulder_' + k]], J[JI['elbow_' + k]], J[JI['wrist_' + k]], J[JI['knuckle_' + k]] = sh, el, wr, kn_
            J[JI['fingertip_' + k]] = kn_ + hd * 5.0 * s
            th, kn = math.radians(p['leg_th_' + k]), math.radians(p['leg_kn_' + k])
            thigh = norm(F * math.sin(th) - U * math.cos(th) + side * .04)
            shin = norm(F * math.sin(th - kn) - U * math.cos(th - kn))
            fa = math.radians(35.0) - (th - kn)
            foot = norm(F * math.cos(fa) - U * math.sin(fa))
            hp = self.hip[k] * s
            kne = hp + thigh * self.lt[k] * s
            ank = kne + shin * self.ls[k] * s
            J[JI['hip_' + k]], J[JI['knee_' + k]], J[JI['ankle_' + k]], J[JI['ball_' + k]] = hp, kne, ank, ank + foot * self.lfo[k] * s
        return J


def leg_targets(kind, phase, w=1.0):
    """Leg angles (thigh swing forward deg, knee flex deg) for l/r. kind: stand run walk air land roll vault slide hang mantle."""
    if kind in ('run', 'walk'):
        a, kb, kr = (32.0, 20.0, 50.0) if kind == 'run' else (18.0, 8.0, 22.0)
        out = {}
        for k, off in (('l', math.pi), ('r', 0.0)):
            f = phase + off
            out['leg_th_' + k] = a * math.sin(f)
            out['leg_kn_' + k] = kb + kr * (.5 + .5 * math.sin(f + .8))
        return out
    table = {'stand': (2, 5, -2, 5), 'air': (38, 72, 18, 48), 'land': (16, 46, 12, 40), 'roll': (70, 120, 64, 115),
             'vault': (52, 96, 34, 62), 'slide': (2, 6, 42, 96), 'hang': (-4, 24, 3, 30), 'mantle': (62, 112, 20, 40)}
    tl, kl, tr, kr = table.get(kind, table['stand'])
    return {'leg_th_l': tl, 'leg_kn_l': kl, 'leg_th_r': tr, 'leg_kn_r': kr}


def capsules_world(J_world, scale=1.0):
    """List of (a, b, radius) in world space."""
    return [(J_world[JI[a]], J_world[JI[b]], r * scale) for a, b, r in CAPSULES]
