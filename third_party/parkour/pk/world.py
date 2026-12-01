"""Procedural rooftop parkour course: primitives (boxes / cylinders) + a timeline of moves.

Pure Python, no engine. The same generator feeds the UE RGB capture (via episode files) and the lightweight whitebox
renderer, so the control video at inference can be produced without UE. Buildings are dressed in a scene style
(dress.py: windows with frames, ledges, balconies, railings, roof equipment, setbacks, gable roofs).

Coordinates follow UE: centimetres, X/Y ground plane, Z up, yaw in degrees (0 = +X, 90 = +Y), rotators (pitch, yaw, roll).
A primitive is (shape, center xyz, full size xyz, rotator pyr, semantic class, material role):
  shape 0 = box (unit cube centered at the origin, scaled by size), 1 = cylinder (axis Z, diameter size.x/size.y, height size.z).
Semantic classes: 1 ground, 2 roof surface, 3 building / facade / window, 6 obstacle / prop.
"""
import math
import random

from .world_base import (G, MATS, MAT, BOX, CYL, SPHERE, LANE_W, CLS_COIN, CLS_ROCK, d2, left, dot, smooth, Obb, obb_overlap, Piece, Seg, Course, v3, hor,
                         lane_at, rotm, rot_of, mm, vm)
from .dress import Dresser, STYLES, SCENE_STYLE


class CourseBuilder(Dresser):
    """Builds one episode: timeline of parkour moves on flat course roofs + dressed buildings in a scene style."""

    def __init__(self, seed, style='generic', plan=None):
        self.R = random.Random(seed)
        self.plan = plan
        self.style_name = style if style in STYLES else 'generic'
        self.style = STYLES[self.style_name]
        self.course = Course(seed=seed)

    # ------------------------------------------------------------------ primitives
    def prim(self, shape, center, size, rot, cls, mat):
        self.course.prims.append((shape, tuple(float(x) for x in center), tuple(float(x) for x in size),
                                  tuple(float(x) for x in rot), int(cls), MAT[mat] if isinstance(mat, str) else int(mat)))

    def box(self, center, size, yaw, mat, cls):
        self.prim(BOX, center, size, (0.0, yaw, 0.0), cls, mat)

    def obstacle(self, typ, c, s, yaw):
        self.course.obstacles.append({'type': typ, 'center_cm': [round(x, 1) for x in c], 'size_cm': [round(x, 1) for x in s], 'yaw': round(yaw, 2)})

    def course_building(self, p, wall, roof, trim, parapets):
        """Traversable building: flat roof, flush facade detail only."""
        R = self.R
        D = d2(p.yaw)
        s, e = p.a - D * p.ext_a, p.b + D * p.ext_b
        ln = abs(e - s)
        mid = (s + e) / 2
        if ln < 20 or p.z < 50:
            return
        wall_top = p.z - 6
        self.box(v3(mid, wall_top / 2), (ln, 2 * p.half, wall_top), p.yaw, wall, 3)
        self.box(v3(mid, p.z - 3), (ln + 4, 2 * p.half + 4, 6), p.yaw, roof, 2)
        if R.random() < .55:
            self.box(v3(mid, p.z - 24), (ln + 16, 2 * p.half + 16, 16), p.yaw, trim if R.random() < .5 else wall, 3)
        self.facade(p, wall_top, 0, True, True)
        if parapets:
            self.roof_edge(p, wall)

    # ------------------------------------------------------------------ timeline + course
    def build(self):
        R, C = self.R, self.course
        walls = ['wall0', 'wall1', 'wall2']
        roofs = ['roof0', 'roof1']
        speed, Z, half, yaw = R.uniform(520, 760), R.uniform(650, 1450), R.uniform(330, 620), R.uniform(-180, 180)
        if self.plan is not None:
            speed = self.plan['speed_m_s'] * 100
            Z = self.plan['roof_height_m'] * 100
            half = self.plan['roof_width_m'] * 50
        LW = LANE_W
        pos = 0j
        bld = 0
        lane = 0
        T = 0.0
        blockers = []
        b_wall, b_roof, b_par = [], [], []
        obstacle_pts = []
        plan_index = None

        def new_style():
            b_wall.append(R.randint(0, 2)); b_roof.append(R.randint(0, 1)); b_par.append(R.random() < .6)
        new_style()
        st = {'pc': Piece(a=pos, yaw=yaw, half=half, z=Z, ext_a=R.uniform(250, 700), building=0)}

        def piece_obb(p):
            D = d2(p.yaw)
            s, e = p.a - D * p.ext_a, p.b + D * p.ext_b
            return Obb((s + e) / 2, abs(e - s) / 2, p.half, p.yaw, p.building)

        def close(end, ext_b, turn_b):
            pc = st['pc']; pc.b = end; pc.ext_b = ext_b; pc.turn_b = turn_b
            C.pieces.append(pc); blockers.append(piece_obb(pc))
            return pc

        def open_(start, y, h, zz, ext_a, turn_a, new_b):
            nonlocal bld
            if new_b:
                bld += 1; new_style()
            st['pc'] = Piece(a=start, yaw=y, half=h, z=zz, ext_a=ext_a, building=bld, turn_a=turn_a)

        def extra_piece(start, y, h, zz, ln):
            """Building that is part of the course geometry but not of the run (the branch not taken)."""
            nonlocal bld
            bld += 1; new_style()
            pc = Piece(a=start, b=start + d2(y) * ln, yaw=y, half=h, z=zz, building=bld)
            C.pieces.append(pc); blockers.append(piece_obb(pc))
            return pc

        def clear_ahead(frm, y, ln, hw, ignore):
            o = Obb(frm + d2(y) * (ln * .5 + 60), ln * .5, hw + 150, y)
            for b in blockers:
                if b.building != ignore and obb_overlap(o, b):
                    return False
            if ignore != st['pc'].building:
                tmp = Piece(**{**st['pc'].__dict__}); tmp.b = pos; tmp.ext_b = 0
                if obb_overlap(o, piece_obb(tmp)):
                    return False
            return True

        def add(move, label, dur, p0, p1, spd, l0=None, l1=None):
            nonlocal T
            s = Seg(move=move, label=label, t0=T, dur=max(dur, .05), p0=p0, p1=p1, yaw0=yaw, yaw1=yaw, speed=spd,
                    lane0=float(lane if l0 is None else l0), lane1=float(lane if l1 is None else l1))
            if self.plan is not None and plan_index is not None:
                s.plan_index = plan_index
            T += s.dur
            C.segs.append(s)
            return s

        def run_to(ln, spd, label='run'):
            nonlocal pos
            if ln < 1:
                return
            e = pos + d2(yaw) * ln
            add('run', label, ln / spd, v3(pos, Z), v3(e, Z), spd)
            pos = e

        def lane_len(target, spd):
            return max(170.0, spd * R.uniform(.30, .40)) * (1 + .4 * (abs(target - lane) - 1))

        def change_lane(target, spd, ln=None):
            nonlocal pos, lane
            if target == lane:
                return
            d = ln or lane_len(target, spd)
            e = pos + d2(yaw) * d
            add('run', 'lane_left' if target < lane else 'lane_right', d / spd, v3(pos, Z), v3(e, Z), spd, l0=lane, l1=target)
            C.events.append({'type': 'lane_change', 'from': lane, 'to': target, 'seg': len(C.segs) - 1})
            pos = e; lane = target

        def approach(L, target, spd, margin=(120, 260)):
            """Run L along the centre line, ending in lane `target` at least `margin` before the end."""
            if target == lane:
                run_to(L, spd); return
            dch = lane_len(target, spd)
            mg = R.uniform(*margin)
            room = L - dch - mg
            a = R.uniform(0, max(room, 0.0))
            run_to(a, spd); change_lane(target, spd, dch); run_to(max(L - a - dch, mg if room < 0 else 0.0), spd)

        def lane_fits(l, hw=None):
            return abs(l) * LW + 70 <= (hw if hw is not None else half) - 30

        def coin_row(c0, y, n, gap, z, cls_lane):
            """Static row of coins (rotation animated in dynamics); returns prim indices."""
            out = []
            for q in range(n):
                c = c0 + d2(y) * (q * gap)
                C.coins.append(len(C.prims)); out.append(len(C.prims))
                self.prim(CYL, v3(c, z), (38, 38, 6), (0.0, y, 90.0), CLS_COIN, 'gold')
            return out

        s = add('idle', 'stand', R.uniform(.6, 1.4), v3(pos, Z), v3(pos, Z), 0)
        s.h = R.uniform(-35, 35)
        events = R.randint(10, 15)
        if self.plan is not None:
            events = len(self.plan['segments'])
        last_special = -3
        for k in range(events):
            plan_index = k if self.plan is not None else None
            spec = self.plan['segments'][k] if self.plan is not None else None
            L = R.uniform(450, 1300)
            if spec is not None:
                L = spec['approach_m'] * 100
            planned_turn = spec is not None and spec['action'] in ('turn_left', 'turn_right')
            if planned_turn or (spec is None and k > 0 and R.random() < .28):  # turn on the roof
                th = R.uniform(25, 80) * (1 if R.random() < .5 else -1)
                if planned_turn:
                    # UE yaw increases to the right; A/D use the same convention.
                    th = spec['angle_degrees'] * (-1 if spec['action'] == 'turn_left' else 1)
                l1 = min(L * .5, R.uniform(250, 600)); rad = R.uniform(280, 500)
                dd = rad * math.tan(math.radians(abs(th)) * .5)
                corner = pos + d2(yaw) * (l1 + dd)
                ok = clear_ahead(corner, yaw + th, 2600, half, st['pc'].building)
                if planned_turn and not ok:
                    raise ValueError(f'Segment {k + 1}: turn intersects earlier buildings; reduce the angle or add a straight run')
                if not ok:
                    th = -th; ok = clear_ahead(corner, yaw + th, 2600, half, st['pc'].building)
                if ok:
                    run_to(l1, speed)
                    pb = corner + d2(yaw + th) * dd
                    s = add('turn', 'turn', (2 * dd * .92) / speed, v3(pos, Z), v3(pb, Z), speed)
                    s.c = v3(corner, Z); s.yaw1 = yaw + th; s.side = 1.0 if th > 0 else -1.0
                    close(corner, half, True); open_(corner, yaw + th, half, Z, half, True, False)
                    pos = pb; yaw += th; L = max(300, L - l1)
            # ---- pick the event first: it decides which lane the runner has to be in when it gets there
            #      0 vault 1 slide 2 gap 3 long 4 drop 5 climb 6 wallrun 7 balance 8 idle 9 lane-barrier 10 rockfall 11 collapse 12 fork
            #      13 floor collapse (the roof ahead caves in, jump the new hole) 14 ramp / stairs up or down to the next roof
            wts = [.10, .09, .11, .06, .06, .08, .09, .07, .03, .10, .10, .05, .05, .06, .06]
            if k - last_special < 3:
                wts[11] = wts[12] = 0.0
            pick = R.random() * sum(wts); ev = 0
            while ev < len(wts) - 1:
                if pick < wts[ev]:
                    break
                pick -= wts[ev]; ev += 1
            if spec is not None:
                ev = {'run': -1, 'turn_left': -1, 'turn_right': -1,
                      'vault': 0, 'slide': 1, 'gap_jump': 2, 'long_jump': 3,
                      'climb': 5, 'wall_run': 6, 'balance': 7}[spec['action']]
                if ev == 5 and Z + 330 > 2600:
                    raise ValueError(f'Segment {k + 1}: too many climbs; the roof would exceed 26 metres')
            if ev == 3 and Z - 100 < 450: ev = 2
            if ev == 4 and Z - 260 < 420: ev = 2
            if ev == 5 and Z + 330 > 2600: ev = 0
            Dv, Lv = d2(yaw), left(yaw)
            ahead = pos + Dv * L
            if (2 <= ev <= 7 or ev in (13, 14)) and ev != 5 and not clear_ahead(ahead + Dv * 900, yaw, 2400, half, -99):
                if spec is not None:
                    raise ValueError(f'Segment {k + 1}: landing area intersects earlier buildings')
                ev = 0 if R.random() < .5 else 9
            side = 1.0 if R.random() < .5 else -1.0
            if ev in (11, 12):
                th_b = side * (90.0 if ev == 11 else R.uniform(55, 90))
                ex = half / math.sin(math.radians(abs(th_b)))
                l1b = R.uniform(380, 620)
                K = ahead + Dv * l1b
                if not clear_ahead(K + d2(yaw + th_b) * ex, yaw + th_b, 3200, 520, -99):
                    side = -side; th_b = -th_b
                    if not clear_ahead(K + d2(yaw + th_b) * ex, yaw + th_b, 3200, 520, -99):
                        ev = 9
            if ev == 6 and not lane_fits(int(side)):
                ev = 0
            # required lane
            if ev == 6:
                target = int(side)
            elif ev == 7:
                target = 0
            elif ev in (11,):
                target = int(side) if lane_fits(int(side)) else 0
            elif ev == 9:
                target = R.choice([l for l in (-1, 0, 1) if l != lane and lane_fits(l)] or [lane]) if R.random() < .75 else lane
            elif ev == 12:
                target = None
            else:
                target = lane
                if R.random() < .30:   # free lane change for variety (sometimes chasing coins)
                    opts = [l for l in (-1, 0, 1) if l != lane and lane_fits(l)]
                    if opts: target = R.choice(opts)
            # ---------------------------------------------------------------- events
            if ev == -1:  # Explicit straight run (or the exit of a planned turn).
                run_to(L, speed)
            elif ev == 0:  # VAULT (full width or only the runner's lane)
                approach(L, target, speed)
                Dv, Lv = d2(yaw), left(yaw)
                H, Dp = R.uniform(65, 110), R.uniform(30, 110)
                if R.random() < .45:
                    W, off = 2 * half - 40, 0.0
                else:
                    W, off = min(2 * (half - abs(lane) * LW) - 40, R.uniform(150, 2 * LW + 60)), lane * LW
                c = pos + Dv * (160 + Dp * .5) + Lv * off; lv0 = 160 + Dp + 260; e = pos + Dv * lv0
                s = add('vault', 'vault', lv0 / (speed * .85), v3(pos, Z), v3(e, Z), speed * .85)
                s.h = H; s.v0 = (160 - 120) / lv0; s.v1 = (160 + Dp + 160) / lv0
                kind = R.randint(0, 3)
                if kind == 0:
                    self.box(v3(c, Z + H * .5), (Dp, W, H), yaw, walls[b_wall[bld]] if R.random() < .6 else 'trim', 6)
                    self.obstacle('vault_low_wall', v3(c, Z + H * .5), (Dp, W, H), yaw)
                elif kind == 1:
                    wb = min(W, R.uniform(110, 180)); dpx = max(Dp, 70)
                    self.box(v3(c, Z + H * .5), (dpx, wb, H), yaw, 'metal', 6)
                    self.prim(CYL, v3(c, Z + H + 3), (55, 55, 6), (0, yaw, 0), 6, 'dark')
                    self.obstacle('vault_ac_unit', v3(c, Z + H * .5), (dpx, wb, H), yaw)
                elif kind == 2:
                    sz = min(max(H, 60), 95); n = max(1, min(3, int(W / (sz + 6))))
                    for j in range(n):
                        cc = c + Lv * ((j - (n - 1) * .5) * (sz + 6))
                        self.box(v3(cc, Z + sz * .5), (sz, sz, sz), yaw + R.uniform(-6, 6), 'wood', 6)
                    self.obstacle('vault_crates', v3(c, Z + sz * .5), (sz, n * (sz + 6), sz), yaw)
                else:
                    self.box(v3(c, Z + H * .5), (Dp, W, H), yaw, 'trim', 6)
                    self.box(v3(c, Z + H + 4), (Dp + 10, W + 10, 8), yaw, 'metal', 6)
                    self.obstacle('vault_ledge', v3(c, Z + H * .5), (Dp, W, H), yaw)
                obstacle_pts.append(c); pos = e
            elif ev == 1:  # SLIDE
                approach(L, target, speed)
                Dv, Lv = d2(yaw), left(yaw)
                cl, kind = R.uniform(92, 125), R.randint(0, 3)
                if R.random() < .5:
                    W, off = 2 * half - 40, 0.0
                else:
                    W, off = min(2 * (half - abs(lane) * LW) - 40, R.uniform(190, 2 * LW + 80)), lane * LW
                th, hh = 30.0, 0.0
                if kind == 0: th = R.uniform(25, 45)
                elif kind == 1: hh, th = R.uniform(80, 150), R.uniform(8, 15)
                elif kind == 2: hh, th = R.uniform(50, 75), R.uniform(60, 100)
                else: th = 20.0
                head_reach = 175 * math.sin(math.radians(64))
                dtot = max(620 + th, 2.5 * (th + head_reach) + 80)
                xa, xb = .3 * dtot, .7 * dtot - head_reach - th
                c = pos + Dv * ((xa + xb) * .5 + th * .5) + Lv * off
                if kind == 0:
                    self.prim(CYL, v3(c, Z + cl + th * .5), (th, th, W), (0, yaw, 90), 6, 'metal'); self.obstacle('slide_pipe', v3(c, Z + cl + th * .5), (th, W, th), yaw)
                elif kind == 1:
                    self.box(v3(c, Z + cl + hh * .5), (th, W, hh), yaw, 'ad', 6); self.obstacle('slide_sign', v3(c, Z + cl + hh * .5), (th, W, hh), yaw)
                elif kind == 2:
                    self.box(v3(c, Z + cl + hh * .5), (th, W, hh), yaw, 'metal', 6); self.obstacle('slide_duct', v3(c, Z + cl + hh * .5), (th, W, hh), yaw)
                else:
                    self.box(v3(c, Z + cl + 12), (20, W, 24), yaw, 'wood', 6); self.obstacle('slide_beam', v3(c, Z + cl + 12), (20, W, 24), yaw); hh = 24.0
                top = th if kind == 0 else hh
                for sd in (-1, 1):
                    pp = c + Lv * sd * (W * .5 - 6)
                    self.box(v3(pp, Z + (cl + top) * .5), (12, 12, cl + top), yaw, 'metal', 6)
                e = pos + Dv * dtot
                s = add('slide', 'slide', dtot / (speed * .8), v3(pos, Z), v3(e, Z), speed * .8); s.h = cl
                obstacle_pts.append(c); pos = e
            elif ev in (2, 3, 4):  # GAP / LONG JUMP / DROP (full width)
                approach(L, target, speed)
                Dv, Lv = d2(yaw), left(yaw)
                margin = R.uniform(30, 90)
                W = R.uniform(180, 420) if ev == 2 else R.uniform(420, 650) if ev == 3 else R.uniform(60, 250)
                dz = R.uniform(-120, 60) if ev == 2 else R.uniform(-300, -80) if ev == 3 else R.uniform(-480, -260)
                if spec is not None:
                    W = spec['gap_m'] * 100
                    dz = 0.0
                if Z + dz < 420: dz = 420 - Z
                spd = speed * 1.12 if ev == 3 else speed
                edge = pos + Dv * margin; far = edge + Dv * W; land = far + Dv * R.uniform(60, 140)
                close(edge, 0, False)
                new_half = R.uniform(330, 640)
                if spec is not None:
                    new_half = self.plan['roof_width_m'] * 50
                open_(far, yaw, new_half, Z + dz, 0, False, True)
                dist = abs(land - pos); ta = max(dist / spd, .42)
                vmin = max(R.uniform(70, 160) if ev == 4 else R.uniform(150, 260), math.sqrt(2 * G * max(dz, 0)) + 120)
                ta_min = (vmin + math.sqrt(vmin * vmin - 2 * G * dz)) / G
                if ta < ta_min:
                    ta = ta_min; land = pos + Dv * (spd * ta)
                v0 = (dz + .5 * G * ta * ta) / ta
                s = add('air', 'gap_jump' if ev == 2 else 'long_jump' if ev == 3 else 'drop', ta, v3(pos, Z), v3(land, Z + dz), spd); s.v0 = v0
                Z += dz; half = new_half; pos = land
                if ev == 4:
                    e = pos + Dv * (spd * .7 * .75); add('roll', 'safety_roll', .7, v3(pos, Z), v3(e, Z), spd * .75); pos = e
                else:
                    e = pos + Dv * (spd * .22); add('land', 'land', .22, v3(pos, Z), v3(e, Z), spd * .9); pos = e
            elif ev == 5:  # CLIMB (full width wall)
                approach(L, target, speed)
                Dv, Lv = d2(yaw), left(yaw)
                dz = R.uniform(170, 320); wall = pos + Dv * 180
                if not clear_ahead(wall, yaw, 2400, half, -99):
                    if spec is not None:
                        raise ValueError(f'Segment {k + 1}: climbing wall intersects earlier buildings')
                    run_to(600, speed); continue
                close(wall, 0, False); new_half = R.uniform(330, 640)
                if spec is not None:
                    new_half = self.plan['roof_width_m'] * 50
                open_(wall, yaw, new_half, Z + dz, 0, False, True)
                e = wall + Dv * 200
                s = add('climb', 'climb', R.uniform(1.5, 2.0), v3(pos, Z), v3(e, Z + dz), speed * .6); s.h = dz; s.c = v3(wall - Dv * 48, Z)
                Z += dz; half = new_half; pos = e
            elif ev == 6:  # WALL RUN: the wall is next to the left or right lane only
                approach(L, target, speed, margin=(200, 380))
                Dv, Lv = d2(yaw), left(yaw)
                margin, W, dz = R.uniform(30, 80), R.uniform(450, 800), R.uniform(-60, 0)
                lat, thick, wh = R.uniform(85, 115), R.uniform(300, 700), R.uniform(350, 800)
                wl = W + R.uniform(250, 600)
                edge = pos + Dv * margin; far = edge + Dv * W; land = far + Dv * R.uniform(60, 120)
                wc = edge + Dv * (W * .5) + Lv * side * (abs(lane) * LW + lat + thick * .5)
                close(edge, 0, False)
                wp = Piece(a=wc - Dv * (wl * .5), b=wc + Dv * (wl * .5), yaw=yaw, half=thick * .5, z=Z + wh, building=1000 + k)
                C.pieces.append(wp); o = piece_obb(wp); o.building = 5000 + k; blockers.append(o)
                new_half = R.uniform(330, 640); open_(far, yaw, new_half, Z + dz, 0, False, True)
                if spec is not None:
                    new_half = self.plan['roof_width_m'] * 50
                    st['pc'].half = new_half
                s = add('wall_run', 'wall_run', abs(land - pos) / (speed * 1.05), v3(pos, Z), v3(land, Z + dz), speed * 1.05)
                s.side = side; s.v0 = lat - 42; s.h = R.uniform(55, 85)
                C.events.append({'type': 'wall_run', 'side': int(side), 'seg': len(C.segs) - 1})
                Z += dz; half = new_half; pos = land
                e = pos + Dv * speed * .2; add('land', 'land', .2, v3(pos, Z), v3(e, Z), speed); pos = e
            elif ev == 7:  # BALANCE: the beam is on the middle lane only
                approach(L, 0, speed, margin=(150, 300))
                Dv, Lv = d2(yaw), left(yaw)
                margin, W, pw, bs = R.uniform(20, 60), R.uniform(380, 900), R.uniform(25, 40), R.uniform(170, 260)
                edge = pos + Dv * margin; far = edge + Dv * W
                close(edge, 0, False); new_half = R.uniform(330, 640); open_(far, yaw, new_half, Z, 0, False, True)
                if spec is not None:
                    new_half = self.plan['roof_width_m'] * 50
                    st['pc'].half = new_half
                mid = (edge + far) / 2; steel = R.random() < .35
                self.box(v3(mid, Z - 7), (W + 60, pw, 14), yaw, 'metal' if steel else 'wood', 6)
                self.obstacle('balance_beam' if steel else 'balance_plank', v3(mid, Z - 7), (W + 60, pw, 14), yaw)
                e = far + Dv * 120
                add('balance', 'balance', abs(e - pos) / bs, v3(pos, Z), v3(e, Z), bs)
                C.events.append({'type': 'balance', 'seg': len(C.segs) - 1})
                half = new_half; pos = e
            elif ev == 8:  # IDLE / LOOK AROUND
                approach(L, target, speed)
                s = add('idle', 'look_around', R.uniform(.8, 2.4), v3(pos, Z), v3(pos, Z), 0); s.h = R.uniform(-60, 60)
            elif ev == 9:  # LANE BARRIER: tall blocks on one or two lanes, the runner switches to the free one
                free = target
                blocked = [l for l in (-1, 0, 1) if l != free and lane_fits(l)]
                if len(blocked) == 2 and R.random() < .4:
                    blocked = [l for l in blocked if l == lane] or blocked[:1]
                approach(L, free, speed, margin=(160, 320))
                Dv, Lv = d2(yaw), left(yaw)
                dpt = R.uniform(70, 170); db = R.uniform(120, 260)
                kind = R.randint(0, 3)
                for l in blocked:
                    c = pos + Dv * (db + dpt * .5) + Lv * (l * LW)
                    H = R.uniform(170, 260); wb = LW * R.uniform(.86, .98)
                    if kind == 0:     # crate stack
                        h1 = H * .5
                        self.box(v3(c, Z + h1 * .5), (dpt, wb, h1), yaw + R.uniform(-4, 4), 'wood', 6)
                        self.box(v3(c + Dv * R.uniform(-8, 8), Z + h1 * 1.5), (dpt * .9, wb * .9, h1), yaw + R.uniform(-8, 8), 'wood', 6)
                    elif kind == 1:   # tall machine
                        self.box(v3(c, Z + H * .5), (dpt, wb, H), yaw, 'metal', 6)
                        self.box(v3(c, Z + H + 6), (dpt + 8, wb + 8, 12), yaw, 'dark', 6)
                    elif kind == 2:   # water tank
                        dd_ = min(wb, dpt * 1.3 + 40)
                        self.prim(CYL, v3(c, Z + H * .5), (dd_, dd_, H), (0, yaw, 0), 6, 'metal')
                    else:             # concrete block with an ad board
                        self.box(v3(c, Z + H * .5), (dpt, wb, H), yaw, 'concrete', 6)
                        self.box(v3(c - Dv * (dpt * .5 + 2), Z + H * .6), (4, wb * .8, H * .5), yaw, 'ad', 6)
                    obstacle_pts.append(c)
                    self.obstacle('lane_barrier', v3(c, Z + H * .5), (dpt, wb, H), yaw)
                C.events.append({'type': 'lane_barrier', 'blocked': blocked, 'free': free, 'seg': len(C.segs) - 1})
                run_to(db + dpt + R.uniform(150, 300), speed)
            elif ev == 10:  # ROCK FALL: a boulder crashes onto the runner's lane ahead, the runner dodges sideways
                lr = lane
                opts = [l for l in (-1, 0, 1) if l != lr and lane_fits(l)]
                f = R.choice(sorted(opts, key=lambda l: abs(l - lr))[:1] if R.random() < .7 else opts)
                run_to(max(0.0, L - 600), speed)
                Dv, Lv = d2(yaw), left(yaw)
                Dr = R.uniform(950, 1300)
                lead = R.uniform(.95, 1.25)
                d_imp = max(60.0, Dr - speed * lead)
                react = speed * R.uniform(.12, .22)
                dch = lane_len(f, speed)
                ref0 = pos
                rocks = [(lr, Dr, 0.0)]
                if R.random() < .45:
                    others = [l for l in (-1, 0, 1) if l not in (lr, f) and lane_fits(l)]
                    if others:
                        rocks.append((others[0], Dr + R.uniform(-150, 350), R.uniform(-.35, .45)))
                for (lx, dx, dt) in rocks:
                    c = ref0 + Dv * dx + Lv * (lx * LW)
                    sx = R.uniform(150, 195); size = (sx, sx * R.uniform(.78, .95), sx * R.uniform(.62, .8))
                    zc = Z + size[2] * .42
                    rest_rot = (R.uniform(-15, 15), R.uniform(-180, 180), R.uniform(-15, 15))
                    Mr = rotm(*rest_rot)
                    parts = []   # lumpy boulder: a main ellipsoid + 2-3 smaller ones, all moving rigidly together
                    for q in range(R.randint(3, 4)):
                        if q == 0:
                            off, ps, lr = (0.0, 0.0, 0.0), size, (0.0, 0.0, 0.0)
                        else:
                            off = (R.uniform(-.3, .3) * size[0], R.uniform(-.3, .3) * size[1], R.uniform(-.05, .22) * size[2])
                            k_ = R.uniform(.45, .7); ps = (size[0] * k_, size[1] * k_ * R.uniform(.8, 1.1), size[2] * k_ * R.uniform(.8, 1.1))
                            lr = (R.uniform(-35, 35), R.uniform(-180, 180), R.uniform(-35, 35))
                        o = vm(off, Mr)
                        parts.append((len(C.prims), off, lr))
                        self.prim(2, (c.real + o[0], c.imag + o[1], zc + o[2]), ps, rot_of(mm(rotm(*lr), Mr)), CLS_ROCK, 'rock')
                    idx = parts[0][0]
                    debris = []
                    for _ in range(R.randint(5, 8)):
                        ds = R.uniform(18, 42)
                        debris.append(len(C.prims))
                        self.prim(2, v3(c, Z - 500), (ds, ds * R.uniform(.7, 1), ds * R.uniform(.6, .9)), (0, 0, 0), CLS_ROCK, 'rock')
                    C.dyn.append({'kind': 'rock', 'prim': idx, 'parts': parts, 'rest_rot': rest_rot, 'debris': debris, 'ref': v3(ref0 + Dv * dx, Z), 'seg': len(C.segs), 'lead': lead + dt,
                                  'rest': v3(c, zc), 'roof_z': Z, 'drop_h': R.uniform(900, 1500), 'drift': (R.uniform(-150, 150), R.uniform(-150, 150)),
                                  'spin': (R.uniform(-1, 1), R.uniform(-1, 1), R.uniform(-1, 1)), 'spin_deg': R.uniform(180, 420), 'half': half, 'yaw': yaw,
                                  'center': v3(ref0, Z)})
                    obstacle_pts.append(c)
                    self.obstacle('fallen_rock', v3(c, zc), size, yaw)
                C.events.append({'type': 'rock_fall', 'lane': lr, 'dodge_to': f, 'rocks': len(rocks), 'seg': len(C.segs)})
                run_to(d_imp + react, speed)
                change_lane(f, speed, dch)
                run_to(max(120.0, Dr - (d_imp + react + dch)) + R.uniform(250, 420), speed)
            elif ev == 13:  # FLOOR COLLAPSE: a slab of roof caves in just before the runner reaches it; he jumps the hole
                approach(L, target, speed)
                Dv, Lv = d2(yaw), left(yaw)
                margin, W = R.uniform(60, 120), R.uniform(230, 380)
                edge = pos + Dv * margin; far = edge + Dv * W; land = far + Dv * R.uniform(60, 140)
                close(edge, 0, False)
                open_(far, yaw, half, Z, 0, False, False)
                slab_c = v3(edge + Dv * (W * .5), Z - 20)
                idx = len(C.prims)
                self.box(slab_c, (W + 2, 2 * half + 4, 40), yaw, roofs[b_roof[min(bld, len(b_roof) - 1)]], 2)
                debris = []
                for _ in range(R.randint(6, 9)):
                    ds = R.uniform(25, 55)
                    debris.append(len(C.prims))
                    self.box(v3(edge, Z - 500), (ds, ds * R.uniform(.6, 1), ds * R.uniform(.4, .8)), 0.0, 'concrete', 3)
                C.dyn.append({'kind': 'floor', 'prim': idx, 'debris': debris, 'ref': v3(edge, Z), 'lead': R.uniform(.75, 1.05), 'yaw': yaw,
                              'center': slab_c, 'roof_z': Z, 'half': half, 'W': W})
                C.events.append({'type': 'floor_collapse', 'seg': len(C.segs)})
                obstacle_pts.append(edge + Dv * (W * .5))
                dist = abs(land - pos); ta = max(dist / speed, .45)
                vmin = R.uniform(170, 260); ta_min = 2 * vmin / G
                if ta < ta_min:
                    ta = ta_min; land = pos + Dv * (speed * ta)
                v0 = (.5 * G * ta * ta) / ta
                s = add('air', 'gap_jump', ta, v3(pos, Z), v3(land, Z), speed); s.v0 = v0
                pos = land
                e = pos + Dv * (speed * .22); add('land', 'land', .22, v3(pos, Z), v3(e, Z), speed * .9); pos = e
            elif ev == 14:  # RAMP / STAIRS across a narrow street to a higher or lower roof (all three lanes)
                approach(L, target, speed)
                Dv, Lv = d2(yaw), left(yaw)
                up = R.random() < .55
                dz = R.uniform(150, 360) * (1 if up else -1)
                if Z + dz > 2600 or Z + dz < 420: dz = -dz
                W = max(abs(dz) * R.uniform(1.6, 2.4), 380.0)
                margin = R.uniform(30, 80)
                edge = pos + Dv * margin; far = edge + Dv * W
                close(edge, 0, False)
                new_half = R.uniform(330, 640)
                open_(far, yaw, new_half, Z + dz, 0, False, True)
                wr = min(2 * LW + R.uniform(110, 170), 2 * min(half, new_half) - 40)
                mid = edge + Dv * (W * .5)
                if R.random() < .55:   # sloped ramp (plank / steel / concrete)
                    ln = math.hypot(W + 40, dz); pit = math.degrees(math.atan2(dz, W + 40))
                    self.prim(BOX, v3(mid, Z + dz * .5 - 10), (ln, wr, 20), (pit, yaw, 0.0), 2, R.choice(['wood', 'metal', 'concrete']))
                    for sd in (-1, 1):   # side rails
                        self.prim(BOX, v3(mid + Lv * sd * (wr * .5 + 4), Z + dz * .5 + 80), (ln, 6, 6), (pit, yaw, 0.0), 6, 'metal')
                    kind = 'ramp'
                else:                  # stairs: a run of steps (tread length matches the rise)
                    n = max(4, int(abs(dz) / 32)); tread = (W + 40) / n; rise = dz / n
                    mat = R.choice(['concrete', 'wood', 'metal'])
                    for q in range(n):
                        top = Z + rise * (q + 1) if up else Z + rise * q
                        h_ = 30.0
                        c = edge - Dv * 20 + Dv * (tread * (q + .5))
                        self.box(v3(c, top - h_ * .5), (tread + 2, wr, h_), yaw, mat, 2)
                    kind = 'stairs'
                self.obstacle(kind + ('_up' if up else '_down'), v3(mid, Z + dz * .5), (W, wr, abs(dz)), yaw)
                C.events.append({'type': kind, 'dz': round(dz), 'seg': len(C.segs)})
                spd = speed * (.8 if up else .95)
                e = far + Dv * R.uniform(60, 120)
                add('run', 'run', abs(e - pos) / spd, v3(pos, Z), v3(e, Z + dz), spd)
                Z += dz; half = new_half; pos = e
            elif ev in (11, 12):  # COLLAPSE (a tower falls over the street and becomes a bridge) / FORK (plank to the side vs gap ahead)
                collapse = ev == 11
                take_side = collapse or R.random() < .5
                if take_side:
                    approach(L, int(side) if lane_fits(int(side)) else 0, speed, margin=(140, 260))
                else:
                    run_to(L, speed)
                Dv, Lv = d2(yaw), left(yaw)
                yb = yaw + th_b
                Db, Rb = d2(yb), left(yb)
                rad = R.uniform(230, 320); dd = rad * math.tan(math.radians(abs(th_b)) * .5)
                K = pos + Dv * l1b
                ex = half / math.sin(math.radians(abs(th_b)))
                S = K + Db * ex                     # where the bridge leaves A's side
                Lbr = R.uniform(480, 820)           # street width under the bridge
                Dstart = S + Db * Lbr
                halfD, lenD = R.uniform(330, 600), R.uniform(1600, 2600)
                bw = R.uniform(240, 320) if collapse else R.uniform(160, 240)
                extA = R.uniform(max(260.0, half * .9), max(320.0, 900.0))
                pcA = close(K, extA, False)
                # parapet opening where the bridge leaves A (piece-local: offset of K from the piece middle along A)
                sA, eA = pcA.a - Dv * pcA.ext_a, pcA.b + Dv * pcA.ext_b
                pcA.openings.append((int(math.copysign(1, th_b)), dot(K - (sA + eA) / 2, Dv), bw * .5 / math.sin(math.radians(abs(th_b))) + 40))
                obstacle_pts.extend([S, K, (S + Dstart) / 2])
                blockers.append(Obb((S + Dstart) / 2, Lbr * .5 + 60, bw * .5 + 60, yb, -5))
                Zb = Z
                if collapse:
                    Lt, tt = Lbr + 140, 50.0
                    idx = len(C.prims)
                    hinge = v3(Dstart, Z - 14)
                    self.box(v3(Dstart + Db * (tt * .5), Z - 14 + Lt * .5), (tt, bw, Lt), yb, walls[R.randint(0, 2)], 3)  # upright, replaced per step
                    debris = []
                    for _ in range(R.randint(7, 11)):
                        ds = R.uniform(25, 60)
                        debris.append(len(C.prims))
                        self.box(v3(Dstart, Z - 500), (ds, ds * R.uniform(.6, 1), ds * R.uniform(.5, .9)), 0.0, 'concrete', 3)
                    C.dyn.append({'kind': 'tower', 'prim': idx, 'debris': debris, 'hinge': hinge, 'yb': yb, 'L': Lt, 'w': bw, 't': tt,
                                  'ref': v3(K - Dv * dd, Z), 'seg': len(C.segs), 'lead': R.uniform(.45, .7), 'Tf': R.uniform(1.35, 1.7), 'roof_z': Z})
                    self.obstacle('collapse_bridge', v3(Dstart - Db * (Lt * .5), Z + tt * .5 - 14), (Lt, bw, tt), yb)
                    Zb = Z + tt - 14 - 2
                    C.events.append({'type': 'collapse_bridge', 'side': int(math.copysign(1, th_b)), 'seg': len(C.segs)})
                else:
                    pt = R.uniform(14, 22)
                    plank = (Lbr + 160, bw, pt)
                    self.box(v3(S + Db * (Lbr * .5), Z + pt * .5 - 8), plank, yb, 'wood' if R.random() < .6 else 'metal', 6)
                    self.obstacle('fork_plank', v3(S + Db * (Lbr * .5), Z + pt * .5 - 8), plank, yb)
                    Zb = Z + pt - 8
                # the side building D, and (fork) the straight-ahead building C across a jumpable gap
                Wg = R.uniform(200, 380); dzC = R.uniform(-120, 40)
                Cstart = K + Dv * (extA + Wg)
                if take_side:
                    if not collapse:
                        extra_piece(Cstart, yaw, R.uniform(330, 600), Z + dzC, R.uniform(1500, 2400))
                        C.events.append({'type': 'fork', 'taken': 'side', 'side': int(math.copysign(1, th_b)), 'seg': len(C.segs)})
                    # runner: lane -> side (done), turn onto the bridge line, cross, continue on D
                    run_to(max(0.0, l1b - dd), speed)
                    p0 = pos
                    p1 = K + Db * dd
                    s = add('turn', 'turn', (2 * dd * .92) / speed, v3(p0, Z), v3(p1, Z), speed, l0=lane, l1=0)
                    s.c = v3(K, Z); s.yaw1 = yb; s.side = 1.0 if th_b > 0 else -1.0
                    lane = 0; yaw = yb; pos = p1
                    run_to(max(0.0, abs(S - p1) - 70), speed)
                    up = pos + Db * 110
                    add('run', 'bridge', 110 / speed, v3(pos, Z), v3(up, Zb), speed); pos = up
                    e = Dstart - Db * 60
                    add('run', 'bridge', abs(e - pos) / speed, v3(pos, Zb), v3(e, Zb), speed); pos = e
                    dn = Dstart + Db * 90
                    add('run', 'bridge', 150 / speed, v3(pos, Zb), v3(dn, Z), speed); pos = dn
                    open_(Dstart, yb, halfD, Z, 0, False, True)
                    half = halfD
                    last_special = k
                else:
                    # fork, straight taken: the plank + D stay as geometry, the runner jumps the gap to C
                    extra_piece(Dstart, yb, halfD, Z, lenD)
                    C.events.append({'type': 'fork', 'taken': 'straight', 'side': int(math.copysign(1, th_b)), 'seg': len(C.segs)})
                    run_to(l1b + extA - R.uniform(30, 80), speed)
                    land = Cstart + Dv * R.uniform(60, 140)
                    dist = abs(land - pos); ta = max(dist / speed, .42)
                    vmin = max(R.uniform(150, 260), math.sqrt(2 * G * max(dzC, 0)) + 120)
                    ta_min = (vmin + math.sqrt(vmin * vmin - 2 * G * dzC)) / G
                    if ta < ta_min:
                        ta = ta_min; land = pos + Dv * (speed * ta)
                    v0 = (dzC + .5 * G * ta * ta) / ta
                    nh = R.uniform(330, 600)
                    open_(Cstart, yaw, nh, Z + dzC, 0, False, True)
                    s = add('air', 'gap_jump', ta, v3(pos, Z), v3(land, Z + dzC), speed); s.v0 = v0
                    Z += dzC; half = nh; pos = land
                    e = pos + Dv * (speed * .22); add('land', 'land', .22, v3(pos, Z), v3(e, Z), speed * .9); pos = e
                    last_special = k
            if spec is not None and spec.get('recovery_s', 0):
                before_recovery = len(C.segs)
                run_to(speed * spec['recovery_s'], speed)
                if len(C.segs) > before_recovery:
                    C.segs[-1].planned_duration = spec['recovery_s']
        plan_index = None
        run_to(R.uniform(400, 900), speed)
        close(pos, R.uniform(250, 600), False)
        self._speed_continuity()
        self._coins(obstacle_pts)
        self._geometry(walls, roofs, b_wall, b_roof, b_par, blockers, obstacle_pts)
        C.look = {'a1': R.uniform(0, 9), 'a2': R.uniform(0, 4), 'w1': R.uniform(.3, .9), 'w2': R.uniform(1.1, 2.2), 'p1': R.uniform(0, 6.28), 'p2': R.uniform(0, 6.28),
                  'base_pitch': R.uniform(-13, -4), 'pitch_a': R.uniform(0, 4), 'fov': R.uniform(78, 92), 'eye_fwd': R.uniform(8, 16)}   # v3: 84-100 stretched the near roof badly at the frame edges
        C.info = {'run_speed_cm_s': speed, 'style': self.style_name, 'lane_w_cm': LANE_W,
                  'events': {t: sum(1 for e in C.events if e['type'] == t) for t in sorted(set(e['type'] for e in C.events))}}
        if self.plan is not None:
            C.info['agent_plan'] = self.plan
        return C

    def _coins(self, obstacle_pts):
        """Gold coins: rows on the runner's lane (following lane changes), bait rows on other lanes, arcs over jumps."""
        R, C = self.R, self.course
        LW = LANE_W

        def free(c, rr=110.0):
            return all(abs(c - o) > rr for o in obstacle_pts)

        def add_coin(c, z, y):
            C.coins.append(len(C.prims))
            self.prim(CYL, (c.real, c.imag, z), (38, 38, 6), (0.0, y, 90.0), CLS_COIN, 'gold')

        for s in C.segs:
            p0, p1 = complex(s.p0[0], s.p0[1]), complex(s.p1[0], s.p1[1])
            ln = abs(p1 - p0)
            Lv = left(s.yaw0)
            if s.move == 'run' and s.label in ('run', 'lane_left', 'lane_right', 'bridge') and ln > 300:
                lane_change = s.lane0 != s.lane1
                if R.random() < (.75 if lane_change else .42):
                    gap = R.uniform(72, 92)
                    n = max(3, min(int((ln - 80) / gap), R.randint(4, 9)))
                    f0 = R.uniform(0, max(0.0, 1 - (n * gap + 40) / ln))
                    for q in range(n):
                        f = f0 + q * gap / ln
                        if f > .97:
                            break
                        c = p0 + (p1 - p0) * f + Lv * (lane_at(s, f) * LW)
                        if free(c):
                            add_coin(c, s.p0[2] + (s.p1[2] - s.p0[2]) * f + 95, s.yaw0)
                if s.label == 'run' and R.random() < .22:   # bait row on another lane (not collected unless the runner goes there)
                    lb = R.choice([l for l in (-1, 0, 1) if l != s.lane0])
                    n = R.randint(3, 6); gap = R.uniform(75, 90)
                    f0 = R.uniform(0, max(0.0, 1 - (n * gap + 40) / ln))
                    for q in range(n):
                        f = f0 + q * gap / ln
                        c = p0 + (p1 - p0) * f + Lv * (lb * LW)
                        if f < .97 and free(c):
                            add_coin(c, s.p0[2] + 95, s.yaw0)
            elif s.move == 'air' and s.label in ('gap_jump', 'long_jump') and R.random() < .55:
                n = R.randint(4, 7)
                for q in range(n):
                    u = .12 + .76 * q / max(1, n - 1)
                    tt = u * s.dur
                    c = p0 + (p1 - p0) * u + Lv * (s.lane0 * LW)
                    add_coin(c, s.p0[2] + s.v0 * tt - .5 * G * tt * tt + 95, s.yaw0)
            elif s.move == 'vault' and R.random() < .3:
                for q in range(3):
                    u = s.v0 + (s.v1 - s.v0) * (.25 + .25 * q)
                    c = p0 + (p1 - p0) * u + Lv * (s.lane0 * LW)
                    add_coin(c, s.p0[2] + .62 * (s.h + 25) + 95, s.yaw0)
        C.info_coins = len(C.coins)

    def _speed_continuity(self):
        """Merge consecutive runs and give every run a trapezoid speed profile matching its neighbours."""
        C = self.course
        merged, remap = [], []
        for s in C.segs:
            # Planned runs retain explicit warm-up, recovery and per-skill
            # boundaries. Merging would move their length/time to another skill.
            if (self.plan is None and merged and s.move == 'run' and merged[-1].move == 'run' and s.label == 'run' and merged[-1].label == 'run'
                    and s.lane0 == s.lane1 == merged[-1].lane0 == merged[-1].lane1 and abs(s.p0[2] - s.p1[2]) < 1 and abs(merged[-1].p0[2] - merged[-1].p1[2]) < 1
                    and abs(((merged[-1].yaw0 - s.yaw0 + 180) % 360) - 180) < .5 and abs(merged[-1].speed - s.speed) < 1):
                merged[-1].p1 = s.p1; merged[-1].dur += s.dur
                remap.append(len(merged) - 1)
                continue
            merged.append(s); remap.append(len(merged) - 1)
        C.segs = merged
        # course events point at segment indices: keep them valid after the merge
        for ev in C.events:
            if isinstance(ev.get('seg'), int):
                ev['seg'] = remap[ev['seg']] if ev['seg'] < len(remap) else len(merged) - 1

        def entry_v(s):
            if s.move == 'idle': return 0.0
            if s.move in ('run', 'turn'): return s.speed
            if s.move == 'climb': return hor(s.p0, s.c) / (.18 * s.dur)
            return hor(s.p0, s.p1) / s.dur

        def exit_v(s):
            if s.move == 'idle': return 0.0
            if s.move in ('run', 'turn'): return s.speed
            if s.move == 'climb':
                dc = d2(s.yaw0); over = (s.c[0] + dc.real * 118, s.c[1] + dc.imag * 118, 0)
                return hor(over, s.p1) / (.15 * s.dur)
            return hor(s.p0, s.p1) / s.dur

        T = 0.0
        for i, s in enumerate(C.segs):
            if s.move == 'run':
                L, V = hor(s.p0, s.p1), s.speed
                vs = min(max(exit_v(C.segs[i - 1]), 0), V * 1.3) if i > 0 else 0.0
                ve = min(max(entry_v(C.segs[i + 1]), 0), V * 1.3) if i + 1 < len(C.segs) else V
                need = (abs(V * V - vs * vs) + abs(V * V - ve * ve)) * .5 / max(L, 1)
                ac = max(850.0, need)
                ta, tb = abs(V - vs) / ac, abs(V - ve) / ac
                dm = max(0.0, L - (vs + V) * .5 * ta - (V + ve) * .5 * tb)
                s.v0, s.v1, s.acc = vs, ve, ac
                s.dur = max(.05, ta + tb + dm / max(V, 1))
                if hasattr(s, 'planned_duration'):
                    # Preserve the requested recovery time as well as distance.
                    # Uniformly retime the native profile; its spatial curve and
                    # endpoints remain identical. This is kinematic, not physics.
                    scale = s.dur / s.planned_duration
                    s.speed *= scale
                    s.v0 *= scale
                    s.v1 *= scale
                    s.acc *= scale * scale
                    s.dur = s.planned_duration
            s.t0 = T
            T += s.dur

    def _geometry(self, walls, roofs, b_wall, b_roof, b_par, blockers, obstacle_pts):
        R, C = self.R, self.course
        xs = [p.a.real for p in C.pieces] + [p.b.real for p in C.pieces]
        ys = [p.a.imag for p in C.pieces] + [p.b.imag for p in C.pieces]
        bmin, bmax = complex(min(xs), min(ys)), complex(max(xs), max(ys))
        center = (bmin + bmax) / 2
        self.box(v3(center, -50), (400000, 400000, 100), 0, 'ground', 1)
        for p in C.pieces:
            is_wall = p.building >= 1000
            b = 0 if is_wall else min(max(p.building, 0), len(b_wall) - 1)
            self.course_building(p, walls[R.randint(0, 2)] if is_wall else walls[b_wall[b]], roofs[0] if is_wall else roofs[b_roof[b]], 'trim',
                                 (not is_wall) and b_par[b])
            if is_wall:
                continue
            # roof equipment away from the running line and the obstacles
            D, Lf = d2(p.yaw), left(p.yaw)
            s, e = p.a - D * p.ext_a, p.b + D * p.ext_b
            ln = abs(e - s); mid = (s + e) / 2
            n = R.randint(0, min(max(int(ln / 400), 0), 5))
            for _ in range(n):
                tt = R.uniform(-ln * .5 + 120, ln * .5 - 120) if ln > 240 else 0.0
                if p.half - 150 < 60:
                    break
                lat_min = LANE_W + 75          # keep all three lanes free
                if p.half - 60 < lat_min + 40:
                    break
                lat = (-1 if R.random() < .5 else 1) * R.uniform(lat_min + 40, p.half - 60)
                c = mid + D * tt + Lf * lat
                if any(abs(o - c) < 260 for o in obstacle_pts):
                    continue
                fit = min(p.half - abs(lat) - 20, abs(lat) - lat_min)
                if fit < 35:
                    continue
                self.roof_item(c, p.z, p.yaw + (0 if R.random() < .5 else 90) + R.uniform(-8, 8), fit, walls)
        # filler city around the course (not traversable), aligned with the nearest course piece
        filler = []
        spacing = R.uniform(2100, 2700)
        x = bmin.real - 12000
        while x <= bmax.real + 12000:
            y = bmin.imag - 12000
            while y <= bmax.imag + 12000:
                c = complex(x + R.uniform(-500, 500), y + R.uniform(-500, 500))
                best, byaw = 1e9, 0.0
                for p in C.pieces:
                    D = d2(p.yaw); a = p.a - D * p.ext_a; b = p.b + D * p.ext_b; ab = b - a
                    u = min(max(dot(ab, c - a) / max(1.0, abs(ab) ** 2), 0.0), 1.0)
                    dd = abs(a + ab * u - c) - p.half
                    if dd < best:
                        best, byaw = dd, p.yaw
                y += spacing
                if best > 16000:
                    continue
                o = Obb(c, R.uniform(400, 1100), R.uniform(400, 1100), byaw + (0 if R.random() < .5 else 90))
                inflated = Obb(o.c, o.hx + 250, o.hy + 250, o.yaw)
                if any(obb_overlap(inflated, b) for b in blockers):
                    continue
                h = R.uniform(300, 2600) if best < 3000 else R.uniform(400, 3200)
                self.filler(o, h, best, walls, roofs)
                filler.append(o)
            x += spacing
        C.info['filler_buildings'] = len(filler)


def build_course(seed, style='generic', plan=None):
    return CourseBuilder(seed, style, plan=plan).build()
