"""Architectural dressing from primitives: facades (windows with frames / sills / shutters / balconies / AC units),
floor ledges, plinths, parapets with coping or railings, roof equipment, setback towers, gable roofs.
Everything is a box or a cylinder, so the whitebox renderer and any lightweight runtime can draw it.
Course buildings only get flush details (nothing protrudes into climbs, wall runs or jumps)."""
import cmath
import math

from .world_base import BOX, CYL, SPHERE, Piece, d2, left, v3

STYLES = {
    'generic': dict(win_w=(90, 140), win_h=(120, 180), floor_h=(300, 360), col=(260, 380), frames=.8, shutters=0.0, balcony=.15, ac=.15,
                    ledge=.5, plinth=.5, gable=.1, setback=.3, railing=.3, tower=.05, ads=.25, lit=(.15, .45),
                    dome=0.08, roof={'ac': 3, 'stair': 2, 'tank': 2, 'crates': 1, 'antenna': 1, 'skylight': 2, 'vents': 3, 'solar': 1, 'dish': 1, 'pipes': 1, 'sphere_tank': 1}),
    'mediterranean': dict(win_w=(70, 110), win_h=(120, 170), floor_h=(300, 340), col=(240, 340), frames=.9, shutters=.75, balcony=.35, ac=.1,
                          ledge=.4, plinth=.6, gable=.08, setback=.35, railing=.35, tower=.05, ads=.05, lit=(.15, .4),
                          dome=0.22, roof={'ac': 1, 'stair': 2, 'tank': 3, 'crates': 1, 'antenna': 1, 'skylight': 1, 'vents': 2, 'solar': 2, 'dish': 2, 'pipes': 0, 'sphere_tank': 0}),
    'woodland': dict(win_w=(80, 120), win_h=(110, 160), floor_h=(290, 330), col=(260, 360), frames=.95, shutters=.3, balcony=.2, ac=.05,
                     ledge=.6, plinth=.7, gable=.55, setback=.15, railing=.5, tower=.05, ads=0.0, lit=(.2, .5),
                     dome=0.0, roof={'ac': 1, 'stair': 2, 'tank': 1, 'crates': 3, 'antenna': 1, 'skylight': 2, 'vents': 3, 'solar': 1, 'dish': 0, 'pipes': 0, 'sphere_tank': 0}),
    'desert': dict(win_w=(50, 90), win_h=(70, 120), floor_h=(300, 350), col=(240, 360), frames=.6, shutters=.15, balcony=.05, ac=.1,
                   ledge=.3, plinth=.4, gable=0.0, setback=.5, railing=.15, tower=.15, ads=.05, lit=(.1, .35),
                   dome=0.45, roof={'ac': 1, 'stair': 3, 'tank': 3, 'crates': 2, 'antenna': 1, 'skylight': 1, 'vents': 1, 'solar': 1, 'dish': 2, 'pipes': 0, 'sphere_tank': 1}),
    'snow': dict(win_w=(80, 120), win_h=(110, 160), floor_h=(290, 330), col=(260, 360), frames=.95, shutters=.35, balcony=.25, ac=.05,
                 ledge=.5, plinth=.7, gable=.6, setback=.15, railing=.4, tower=.05, ads=0.0, lit=(.25, .55),
                 dome=0.05, roof={'ac': 1, 'stair': 3, 'tank': 1, 'crates': 2, 'antenna': 2, 'skylight': 2, 'vents': 3, 'solar': 1, 'dish': 1, 'pipes': 0, 'sphere_tank': 0}),
    'japanese': dict(win_w=(90, 150), win_h=(110, 160), floor_h=(290, 330), col=(220, 320), frames=.95, shutters=0.0, balcony=.3, ac=.25,
                     ledge=.75, plinth=.6, gable=.55, setback=.2, railing=.6, tower=.0, ads=.15, lit=(.2, .5),
                     dome=0.0, roof={'ac': 3, 'stair': 2, 'tank': 2, 'crates': 1, 'antenna': 1, 'skylight': 1, 'vents': 2, 'solar': 1, 'dish': 1, 'pipes': 1, 'sphere_tank': 0}),
    'tropical': dict(win_w=(80, 130), win_h=(120, 170), floor_h=(300, 350), col=(260, 360), frames=.8, shutters=.4, balcony=.3, ac=.3,
                     ledge=.4, plinth=.5, gable=.2, setback=.25, railing=.4, tower=.05, ads=.1, lit=(.15, .45),
                     dome=0.1, roof={'ac': 3, 'stair': 2, 'tank': 3, 'crates': 1, 'antenna': 1, 'skylight': 1, 'vents': 2, 'solar': 1, 'dish': 2, 'pipes': 1, 'sphere_tank': 1}),
    'industrial': dict(win_w=(120, 200), win_h=(140, 220), floor_h=(380, 460), col=(300, 420), frames=.9, shutters=0.0, balcony=.05, ac=.4,
                       ledge=.5, plinth=.6, gable=.3, setback=.3, railing=.6, tower=.25, ads=.15, lit=(.2, .5),
                       dome=0.1, roof={'ac': 3, 'stair': 2, 'tank': 3, 'crates': 2, 'antenna': 1, 'skylight': 3, 'vents': 4, 'solar': 0, 'dish': 0, 'pipes': 4, 'sphere_tank': 3}),
    'gothic': dict(win_w=(60, 90), win_h=(180, 260), floor_h=(360, 420), col=(220, 320), frames=.95, shutters=.1, balcony=.1, ac=.0,
                   ledge=.8, plinth=.8, gable=.6, setback=.2, railing=.25, tower=.2, ads=0.0, lit=(.15, .45),
                   dome=0.3, roof={'ac': 0, 'stair': 3, 'tank': 1, 'crates': 1, 'antenna': 1, 'skylight': 2, 'vents': 3, 'solar': 0, 'dish': 0, 'pipes': 0, 'sphere_tank': 0}),
    'cyberpunk': dict(win_w=(140, 220), win_h=(130, 200), floor_h=(320, 380), col=(280, 380), frames=.9, shutters=0.0, balcony=.12, ac=.55,
                      ledge=.6, plinth=.5, gable=0.0, setback=.6, railing=.55, tower=.1, ads=.8, lit=(.35, .7),
                      dome=0.06, roof={'ac': 4, 'stair': 2, 'tank': 2, 'crates': 1, 'antenna': 3, 'skylight': 1, 'vents': 3, 'solar': 1, 'dish': 3, 'pipes': 3, 'sphere_tank': 1}),
    'habitat': dict(win_w=(70, 120), win_h=(70, 110), floor_h=(340, 400), col=(260, 380), frames=.95, shutters=0.0, balcony=.05, ac=.3,
                    ledge=.7, plinth=.7, gable=0.0, setback=.35, railing=.65, tower=.25, ads=.2, lit=(.3, .6),
                    dome=0.5, roof={'ac': 3, 'stair': 2, 'tank': 4, 'crates': 1, 'antenna': 2, 'skylight': 2, 'vents': 3, 'solar': 0, 'dish': 1, 'pipes': 4, 'sphere_tank': 3}),
}
SCENE_STYLE = {'01': 'mediterranean', '02': 'woodland', '03': 'desert', '04': 'snow', '05': 'japanese', '06': 'tropical',
               '07': 'industrial', '08': 'gothic', '09': 'cyberpunk', '10': 'habitat'}


def yaw_of(c):
    return math.degrees(cmath.phase(c))


class Dresser:
    """Mixed into CourseBuilder: needs self.R, self.box(center, size, yaw, mat, cls), self.prim(...), self.style."""

    # ------------------------------------------------------------------ facade units
    def fbox(self, c, z, n, s_n, s_t, s_z, mat, cls=3):
        """Box whose local X is the outward normal n (complex unit) and local Y runs along the wall."""
        self.box(v3(c, z), (s_n, s_t, s_z), yaw_of(n), mat, cls)

    def window_unit(self, c, z, n, t, ww, wh, f, frames, shutters, balcony, ac, lit):
        self.fbox(c + n * 1, z, n, 2, ww, wh, 'glass_lit' if lit else 'glass')
        if frames:
            self.fbox(c + n * 2, z + wh / 2 + f / 2, n, 4, ww + 2 * f, f, 'frame')
            self.fbox(c + n * 2, z - wh / 2 - f / 2, n, 4, ww + 2 * f, f, 'frame')
            for sg in (-1, 1):
                self.fbox(c + t * sg * (ww / 2 + f / 2) + n * 2, z, n, 4, f, wh, 'frame')
            self.fbox(c + n * 6, z - wh / 2 - f - 3, n, 12, ww + 2 * f + 10, 6, 'trim')
        if shutters:
            for sg in (-1, 1):
                self.fbox(c + t * sg * (ww / 2 + f + ww / 4 + 2) + n * 2.5, z, n, 3, ww / 2, wh + f, 'shutter')
        if balcony:
            bw, bd, zb = ww + 90, 95, z - wh / 2 - f - 8
            self.fbox(c + n * (bd / 2), zb, n, bd, bw, 14, 'concrete')
            self.fbox(c + n * (bd - 3), zb + 100, n, 5, bw, 5, 'metal')
            self.fbox(c + n * (bd - 3), zb + 50, n, 4, bw, 4, 'metal')
            for sg in (-1, 1):
                self.fbox(c + t * sg * (bw / 2 - 2) + n * (bd / 2), zb + 100, n, bd, 5, 5, 'metal')
            for q in range(5):
                tt = -bw / 2 + 3 + q * (bw - 6) / 4
                self.fbox(c + t * tt + n * (bd - 3), zb + 53, n, 4, 4, 92, 'metal')
        elif ac:
            self.fbox(c + n * 17, z - wh / 2 - f - 48, n, 32, 78, 56, 'metal')

    def faces(self, p):
        D, L = d2(p.yaw), left(p.yaw)
        s, e = p.a - D * p.ext_a, p.b + D * p.ext_b
        ln, mid = abs(e - s), (s + e) / 2
        out = []
        for sg in (-1, 1):
            out.append((mid + L * sg * p.half, L * sg, D, ln / 2))
            out.append((mid + D * sg * ln / 2, D * sg, L, p.half))
        return mid, ln, out

    def facade(self, p, wall_top, z0, rich, course, plain=False):
        """Windows / ledges on the four faces of a box building between z0 and wall_top."""
        R, st = self.R, self.style
        mid, ln, faces = self.faces(p)
        fh, col = R.uniform(*st['floor_h']), R.uniform(*st['col'])
        ww, wh, skip, f = R.uniform(*st['win_w']), R.uniform(*st['win_h']), R.uniform(.04, .3), R.uniform(6, 10)
        frames = rich or (R.random() < st['frames'])
        shutters = (not course) and rich and R.random() < st['shutters']
        balc = 0.0 if (course or not rich) else st['balcony']
        acp = 0.0 if (course or not rich) else st['ac']
        lit_p = R.uniform(*st['lit'])
        if not plain and R.random() < st['ledge']:
            zz = z0 + fh
            th = R.uniform(10, 18)
            while zz < wall_top - 60:
                self.box(v3(mid, zz), (ln + 14, 2 * p.half + 14, th), p.yaw, 'trim', 3)
                zz += fh * (1 if R.random() < .7 else 2)
        if not plain and z0 < 1 and R.random() < st['plinth']:
            ph = R.uniform(60, 130)
            self.box(v3(mid, ph / 2), (ln + 8, 2 * p.half + 8, ph), p.yaw, 'concrete', 3)
        z = wall_top - R.uniform(70, 130) - wh * .5   # floors are laid out from the top, where the runner looks
        while z - wh * .5 > z0 + 40:
            for c0, n, t, ht in faces:
                tt = -ht + col * .6
                while tt < ht - col * .4:
                    if R.random() > skip:
                        self.window_unit(c0 + t * tt, z, n, t, ww, wh, f, frames, shutters, R.random() < balc, R.random() < acp, R.random() < lit_p)
                    tt += col
            z -= fh

    # ------------------------------------------------------------------ roof edge
    def roof_edge(self, p, wall, course_turns=True):
        R, st = self.R, self.style
        D, L = d2(p.yaw), left(p.yaw)
        s, e = p.a - D * p.ext_a, p.b + D * p.ext_b
        ln, mid = abs(e - s), (s + e) / 2
        a0 = -ln * .5 + (2 * p.half + 80 if p.turn_a else 0)
        b0 = ln * .5 - (2 * p.half + 80 if p.turn_b else 0)
        if b0 - a0 <= 120:
            return
        def spans(side):
            """[a0, b0] minus this side's openings (bridges leaving the roof)."""
            out = [(a0, b0)]
            for sd, at, hw in getattr(p, 'openings', []):
                if sd != side:
                    continue
                nxt = []
                for x0, x1 in out:
                    if at + hw <= x0 or at - hw >= x1:
                        nxt.append((x0, x1)); continue
                    if at - hw - x0 > 40: nxt.append((x0, at - hw))
                    if x1 - (at + hw) > 40: nxt.append((at + hw, x1))
                out = nxt
            return out
        if R.random() < st['railing']:
            for side in (-1, 1):
                for x0, x1 in spans(side):
                    c = mid + D * ((x0 + x1) * .5) + L * side * (p.half - 8)
                    self.box(v3(c, p.z + 100), (x1 - x0, 5, 5), p.yaw, 'metal', 3)
                    self.box(v3(c, p.z + 50), (x1 - x0, 4, 4), p.yaw, 'metal', 3)
                    n = max(2, int((x1 - x0) / 150))
                    for q in range(n + 1):
                        cc = mid + D * (x0 + (x1 - x0) * q / n) + L * side * (p.half - 8)
                        self.box(v3(cc, p.z + 50), (5, 5, 100), p.yaw, 'metal', 3)
        else:
            ph, th = R.uniform(35, 100), R.uniform(18, 30)
            cope = R.random() < .75
            for side in (-1, 1):
                for x0, x1 in spans(side):
                    c = mid + D * ((x0 + x1) * .5) + L * side * (p.half - th * .5)
                    self.box(v3(c, p.z + ph * .5), (x1 - x0, th, ph), p.yaw, wall, 3)
                    if cope:
                        self.box(v3(c, p.z + ph + 3), (x1 - x0 + 6, th + 8, 6), p.yaw, 'trim', 3)

    # ------------------------------------------------------------------ roof equipment (course roofs and visible filler roofs)
    def roof_item(self, c, z, yw, fit, walls):
        R, st = self.R, self.style
        kinds = [k for k, w in st['roof'].items() for _ in range(w)]
        k = kinds[R.randrange(len(kinds))]
        if k == 'ac':
            sz = (min(fit * 2, R.uniform(80, 140)), min(fit * 2, R.uniform(60, 110)), R.uniform(70, 110))
            self.box(v3(c, z + sz[2] * .5), sz, yw, 'metal', 6)
            self.prim(CYL, v3(c, z + sz[2] + 3), (min(sz[0], sz[1]) * .7, min(sz[0], sz[1]) * .7, 6), (0, yw, 0), 6, 'dark')
        elif k == 'stair':
            w1, w2, hh = min(fit * 1.6, R.uniform(140, 240)), min(fit * 1.6, R.uniform(120, 200)), R.uniform(220, 270)
            self.box(v3(c, z + hh * .5), (w1, w2, hh), yw, walls[R.randint(0, 2)], 3)
            self.box(v3(c, z + hh + 4), (w1 + 10, w2 + 10, 8), yw, 'trim', 3)
            n = d2(yw)
            self.fbox(c + n * (w1 / 2 + 1), z + 105, n, 3, min(90, w2 * .6), 205, 'frame')
        elif k == 'tank':
            rr, hh = min(fit, R.uniform(60, 110)), R.uniform(130, 200)
            self.prim(CYL, v3(c, z + 60 + hh * .5), (2 * rr, 2 * rr, hh), (0, 0, 0), 6, 'metal')
            self.prim(CYL, v3(c, z + 60 + hh + 4), (2 * rr + 6, 2 * rr + 6, 8), (0, 0, 0), 6, 'metal')
            for q in range(4):
                lg = c + d2(q * 90 + 45 + yw) * (rr * .7)
                self.box(v3(lg, z + 30), (10, 10, 60), 0, 'metal', 6)
        elif k == 'crates':
            sz = min(fit * 1.4, R.uniform(55, 90))
            self.box(v3(c, z + sz * .5), (sz, sz, sz), yw, 'wood', 6)
            if R.random() < .5:
                self.box(v3(c, z + sz * 1.5 + 2), (sz * .8, sz * .8, sz), yw + 20, 'wood', 6)
        elif k == 'antenna':
            hh = R.uniform(250, 420)
            self.prim(CYL, v3(c, z + hh * .5), (8, 8, hh), (0, 0, 0), 6, 'metal')
            for q in range(2):
                self.box(v3(c, z + hh * (.55 + .2 * q)), (60 - 15 * q, 3, 3), yw + 90 * q, 'metal', 6)
        elif k == 'skylight':
            sz = (min(fit * 2, R.uniform(120, 220)), min(fit * 2, R.uniform(90, 160)), R.uniform(30, 60))
            self.box(v3(c, z + sz[2] * .5), sz, yw, 'trim', 6)
            self.box(v3(c, z + sz[2] + 3), (sz[0] - 16, sz[1] - 16, 6), yw, 'glass', 6)
        elif k == 'vents':
            for q in range(R.randint(1, 3)):
                cc = c + d2(yw + 120 * q) * (25 * q)
                dd, hh = R.uniform(15, 32), R.uniform(50, 120)
                self.prim(CYL, v3(cc, z + hh * .5), (dd, dd, hh), (0, 0, 0), 6, 'metal')
                self.prim(CYL, v3(cc, z + hh + 4), (dd + 10, dd + 10, 8), (0, 0, 0), 6, 'metal')
        elif k == 'solar':
            n = R.randint(2, 4); D2 = d2(yw)
            for q in range(n):
                cc = c + 1j * D2 * ((q - (n - 1) / 2) * 118)
                if abs(cc - c) > fit + 40:
                    continue
                self.prim(BOX, v3(cc, z + 55), (105, 112, 5), (28, yw, 0), 6, 'glass')
                self.box(v3(cc - D2 * 30, z + 22), (6, 6, 44), yw, 'metal', 6)
                self.box(v3(cc + D2 * 30, z + 40), (6, 6, 80), yw, 'metal', 6)
        elif k == 'sphere_tank':   # spherical water / gas tank on legs
            rr = min(fit, R.uniform(55, 95)); zc = z + 70 + rr
            self.prim(SPHERE, v3(c, zc), (2 * rr, 2 * rr, 2 * rr), (0, 0, 0), 6, 'metal')
            for q in range(4):
                lg = c + d2(q * 90 + 45 + yw) * (rr * .75)
                self.box(v3(lg, z + (70 + rr) * .5), (9, 9, 70 + rr), 0, 'metal', 6)
        elif k == 'dish':
            self.prim(CYL, v3(c, z + 45), (8, 8, 90), (0, 0, 0), 6, 'metal')
            self.prim(CYL, v3(c, z + 100), (min(fit * 2, 90), min(fit * 2, 90), 6), (R.uniform(35, 60), yw, 0), 6, 'metal')
        else:  # pipe run on supports
            ln, dd = min(R.uniform(300, 700), fit * 4), R.uniform(15, 30)
            self.prim(CYL, v3(c, z + 30), (dd, dd, ln), (0, yw + 90, 90), 6, 'metal')
            for q in (-1, 0, 1):
                self.box(v3(c + d2(yw) * (q * ln * .4), z + 15), (10, 24, 30), yw, 'metal', 6)

    # ------------------------------------------------------------------ non-traversable buildings around the course
    def filler(self, o, h, best, walls, roofs):
        R, st = self.R, self.style
        rich, near = best < 3500, best < 6000
        p = Piece(a=o.c - d2(o.yaw) * o.hx, b=o.c + d2(o.yaw) * o.hx, yaw=o.yaw, half=o.hy, z=h, building=-1)
        wall, roof = walls[R.randint(0, 2)], roofs[R.randint(0, 1)]
        mid, ln, _ = self.faces(p)
        gable = R.random() < st['gable'] and h < 1800 and p.half < 700
        setback = (not gable) and R.random() < st['setback'] and h > 900
        h1 = h * R.uniform(.55, .75) if setback else h
        p1 = Piece(a=p.a, b=p.b, yaw=p.yaw, half=p.half, z=h1, building=-1)
        self.box(v3(mid, (h1 - 6) / 2), (ln, 2 * p.half, h1 - 6), p.yaw, wall, 3)
        if near:
            self.facade(p1, h1 - 6, 0, rich, False)
        if gable:
            a = (p.half + 15) * math.sqrt(2)
            self.prim(BOX, v3(mid, h1 - 6), (ln + 30, a, a), (0, p.yaw, 45), 2, 'tiles')
        else:
            self.box(v3(mid, h1 - 3), (ln + 4, 2 * p.half + 4, 6), p.yaw, roof, 2)
            if R.random() < .55:
                self.box(v3(mid, h1 - 24), (ln + 16, 2 * p.half + 16, 16), p.yaw, 'trim' if R.random() < .5 else wall, 3)
            if near and R.random() < .6:
                self.roof_edge(p1, wall)
        if setback:
            sx, sy = R.uniform(.5, .8), R.uniform(.5, .8)
            off = d2(p.yaw) * (ln * R.uniform(-.1, .1)) + left(p.yaw) * (p.half * R.uniform(-.1, .1))
            l2, hw2, h2 = ln * sx, p.half * sy, h - h1 + R.uniform(200, 900)
            c2 = mid + off
            p2 = Piece(a=c2 - d2(p.yaw) * l2 / 2, b=c2 + d2(p.yaw) * l2 / 2, yaw=p.yaw, half=hw2, z=h1 + h2, building=-1)
            self.box(v3(c2, h1 + (h2 - 6) / 2), (l2, 2 * hw2, h2 - 6), p.yaw, walls[R.randint(0, 2)], 3)
            self.box(v3(c2, h1 + h2 - 3), (l2 + 4, 2 * hw2 + 4, 6), p.yaw, roof, 2)
            if near:
                self.facade(p2, h1 + h2 - 6, h1, rich, False, plain=True)
            top = h1 + h2
        else:
            top = h1
        if near and not gable:
            n = R.randint(0, 3)
            for _ in range(n):
                c = mid + d2(p.yaw) * R.uniform(-ln * .3, ln * .3) + left(p.yaw) * R.uniform(-p.half * .5, p.half * .5)
                self.roof_item(c, top if not setback else h1, p.yaw + (0 if R.random() < .5 else 90), min(p.half * .4, 120), walls)
        if not gable and R.random() < st.get('dome', 0.0):   # dome (on a drum) on the roof
            rr = min(p.half * R.uniform(.45, .8), ln * .4, R.uniform(180, 520))
            zt = top
            if R.random() < .5:
                dh = R.uniform(.25, .6) * rr
                self.prim(CYL, v3(mid, zt + dh * .5), (2 * rr * .92, 2 * rr * .92, dh), (0, 0, 0), 3, wall)
                self.prim(CYL, v3(mid, zt + dh + 6), (2 * rr * .98, 2 * rr * .98, 12), (0, 0, 0), 3, 'trim')
                zt += dh + 12
            hr = R.uniform(.8, 1.25)
            self.prim(SPHERE, v3(mid, zt), (2 * rr * .9, 2 * rr * .9, 2 * rr * .9 * hr), (0, 0, 0), 2, roof if R.random() < .6 else 'metal')
            if R.random() < .5:
                self.prim(CYL, v3(mid, zt + rr * .9 * hr + 40), (10, 10, 80), (0, 0, 0), 3, 'metal')
        if R.random() < st['tower'] and h > 600:
            rr = R.uniform(120, 260)
            c = mid + d2(p.yaw) * (ln * .5 - rr) * (1 if R.random() < .5 else -1) + left(p.yaw) * (p.half - rr) * (1 if R.random() < .5 else -1)
            ht = h * R.uniform(1.15, 1.5)
            self.prim(CYL, v3(c, ht / 2), (2 * rr, 2 * rr, ht), (0, 0, 0), 3, wall)
            if R.random() < st.get('dome', 0.0) * 1.5:
                self.prim(SPHERE, v3(c, ht), (2 * rr + 10, 2 * rr + 10, (2 * rr + 10) * R.uniform(.9, 1.6)), (0, 0, 0), 2, roof)
            else:
                self.prim(CYL, v3(c, ht + 8), (2 * rr + 20, 2 * rr + 20, 16), (0, 0, 0), 2, roof)
        if best < 4000 and R.random() < st['ads']:
            sc = o.c + left(o.yaw) * (o.hy + 6)
            self.box(v3(sc, min(h1 - 150, R.uniform(400, 900))), (R.uniform(300, 600), 8, R.uniform(150, 300)), o.yaw, 'ad', 3)
        if best < 4000 and st['ads'] > .5 and R.random() < st['ads']:  # vertical neon blades
            n = d2(o.yaw)
            sc = o.c + n * (o.hx + 30)
            hb = R.uniform(300, 700)
            self.box(v3(sc, min(h1 - hb / 2 - 50, R.uniform(500, 1200))), (60, 10, hb), o.yaw, 'ad', 3)
