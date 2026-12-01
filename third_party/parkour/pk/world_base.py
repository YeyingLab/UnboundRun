"""Shared definitions of the procedural rooftop parkour world (geometry types, timeline segments, helpers).

Pure Python, no engine. The same generator feeds the UE RGB capture (via episode files) and the lightweight whitebox
renderer, so the control video at inference can be produced without UE.

Coordinates follow UE: centimetres, X/Y ground plane, Z up, yaw in degrees (0 = +X, 90 = +Y), rotators (pitch, yaw, roll).
A primitive is (shape, center xyz, full size xyz, rotator pyr, semantic class, material role):
  shape 0 = box (unit cube centered at the origin, scaled by size), 1 = cylinder (axis Z, diameter size.x/size.y, height size.z).
  shape 2 = sphere (diameter = size, so a scaled sphere is an ellipsoid; used for falling rocks / debris).
Semantic classes: 1 ground, 2 roof surface, 3 building / facade / window, 6 obstacle / prop, 7 coin, 8 falling rock / debris,
10 player body.
Lanes: the runner moves on three lanes (-1 left, 0 middle, +1 right) LANE_W apart, measured from the course centre line.
Dynamic primitives (coins, falling rocks, collapsing towers) keep their index in the primitive list and get per-step
transforms from dynamics.py (key frames + spin + visibility window), evaluated identically by the renderer and UE.
"""
import cmath
import math
import random
from dataclasses import dataclass, field

G = 980.0  # cm/s^2
MATS = ['ground', 'wall0', 'wall1', 'wall2', 'roof0', 'roof1', 'trim', 'wood', 'metal', 'dark', 'ad',
        'glass', 'glass_lit', 'frame', 'tiles', 'shutter', 'concrete', 'gold', 'rock']
MAT = {m: i for i, m in enumerate(MATS)}
BOX, CYL, SPHERE = 0, 1, 2
LANE_W = 150.0           # lane spacing (cm)
CLS_COIN, CLS_ROCK = 7, 8


def d2(yaw):
    return cmath.exp(1j * math.radians(yaw))


def left(yaw):
    # same convention as the original C++ PkLeft: (-D.y, D.x)  (in UE axes this points to the runner's right)
    return 1j * d2(yaw)


def dot(a, b):
    return (a.conjugate() * b).real


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


@dataclass
class Obb:
    c: complex
    hx: float
    hy: float
    yaw: float
    building: int = -1


def obb_overlap(a, b):
    a0, a1, b0, b1 = d2(a.yaw), left(a.yaw), d2(b.yaw), left(b.yaw)
    dd = b.c - a.c
    for n in (a0, a1, b0, b1):
        ra = a.hx * abs(dot(a0, n)) + a.hy * abs(dot(a1, n))
        rb = b.hx * abs(dot(b0, n)) + b.hy * abs(dot(b1, n))
        if abs(dot(dd, n)) > ra + rb:
            return False
    return True


@dataclass
class Piece:
    a: complex = 0j
    b: complex = 0j
    yaw: float = 0.0
    half: float = 400.0
    z: float = 0.0
    ext_a: float = 0.0
    ext_b: float = 0.0
    building: int = 0
    turn_a: bool = False
    turn_b: bool = False
    openings: list = field(default_factory=list)   # parapet openings: (side +-1, along offset from the piece middle, half width)


@dataclass
class Seg:
    move: str = 'run'          # idle run turn air land roll vault slide climb wall_run balance
    label: str = 'run'         # finer label (stand, look_around, gap_jump, long_jump, drop, safety_roll, ...)
    t0: float = 0.0
    dur: float = 1.0
    p0: tuple = (0.0, 0.0, 0.0)
    p1: tuple = (0.0, 0.0, 0.0)
    c: tuple = (0.0, 0.0, 0.0)
    yaw0: float = 0.0
    yaw1: float = 0.0
    speed: float = 600.0
    h: float = 0.0
    side: float = 0.0
    v0: float = 0.0
    v1: float = 0.0
    acc: float = 0.0
    lane0: float = 0.0         # lane at the start / end of the segment (-1 left, 0 middle, +1 right)
    lane1: float = 0.0
    lu0: float = 0.0           # lane change window as a fraction of the segment (distance for runs, time otherwise)
    lu1: float = 1.0


@dataclass
class Course:
    seed: int
    prims: list = field(default_factory=list)
    segs: list = field(default_factory=list)
    pieces: list = field(default_factory=list)
    obstacles: list = field(default_factory=list)
    look: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    dyn: list = field(default_factory=list)      # dynamic objects (see dynamics.py), resolved after the motion pass
    coins: list = field(default_factory=list)    # prim indices of coins (collected when the runner passes through)
    events: list = field(default_factory=list)   # gameplay events for the metadata (lane changes, rocks, collapse, fork, ...)

    @property
    def duration(self):
        return self.segs[-1].t0 + self.segs[-1].dur if self.segs else 0.0


def v3(p, z):
    return (p.real, p.imag, z)


def hor(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])




def lane_at(s, f):
    """Lane coordinate (float, in lanes) of segment s at fraction f of its lane window parameter."""
    if s.lane0 == s.lane1:
        return s.lane0
    q = (f - s.lu0) / max(1e-6, s.lu1 - s.lu0)
    return s.lane0 + (s.lane1 - s.lane0) * smooth(q)


def lane_slope(s, f):
    """d(lane)/d(fraction) of segment s at fraction f."""
    if s.lane0 == s.lane1:
        return 0.0
    w = max(1e-6, s.lu1 - s.lu0); q = (f - s.lu0) / w
    if q <= 0 or q >= 1:
        return 0.0
    return (s.lane1 - s.lane0) * 6 * q * (1 - q) / w


def rotm(pitch, yaw, roll):
    """UE FRotator -> 3x3 rows = rotated X, Y, Z axes (same as motion.rot_matrix; kept here to avoid an import cycle)."""
    p, y, r = math.radians(pitch), math.radians(yaw), math.radians(roll)
    SP, CP, SY, CY, SR, CR = math.sin(p), math.cos(p), math.sin(y), math.cos(y), math.sin(r), math.cos(r)
    return [[CP * CY, CP * SY, SP],
            [SR * SP * CY - CR * SY, SR * SP * SY + CR * CY, -SR * CP],
            [-(CR * SP * CY + SR * SY), CY * SR - CR * SP * SY, CR * CP]]


def rot_of(M):
    """Rows = local axes -> UE rotator (pitch, yaw, roll)."""
    X, Y, Z = M[0], M[1], M[2]
    return (math.degrees(math.asin(max(-1.0, min(1.0, X[2])))), math.degrees(math.atan2(X[1], X[0])), math.degrees(math.atan2(-Y[2], Z[2])))


def mm(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def vm(v, M):
    """row vector v (local) -> world offset with M rows = local axes."""
    return tuple(sum(v[k] * M[k][j] for k in range(3)) for j in range(3))
