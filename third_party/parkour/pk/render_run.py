"""Render the whitebox control frames of a captured run from its episode files (no UE).
usage: python -m pk.render_run RUNDIR [--episodes DIR] [--check N] [--backend egl] [--quality 95]
Writes RUNDIR/raw/%06d.whitebox.jpg and RUNDIR/whitebox_render.json. --check N also renders semantic ids for N frames
and compares them with UE's ids (pixel agreement, per-class IoU) and the logged camera with the episode table."""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from . import episode as E
from .motion import rot_matrix
from .rig import capsules_world, JI
from .render import WhiteboxRenderer
from .dynamics import dyn_prims_at

ap = argparse.ArgumentParser()
ap.add_argument('run'); ap.add_argument('--episodes'); ap.add_argument('--check', type=int, default=0); ap.add_argument('--backend')
ap.add_argument('--quality', type=int, default=95); ap.add_argument('--force', action='store_true')
a = ap.parse_args()
res = json.load(open(os.path.join(a.run, 'capture_result.json')))
epdir = a.episodes or res['episodes_dir']
n, W, H = res['frames'], res['width'], res['height']
r = WhiteboxRenderer(W, H, backend=a.backend)
pool = ThreadPoolExecutor(6)
cur, J, scale = None, None, 1.0
checks = sorted(set(np.linspace(0, n - 1, a.check).astype(int).tolist())) if a.check else []
agree, cam_err, iou_acc = [], [], {}
t0 = time.time(); futs = []
for f in range(n):
    m = json.load(open(os.path.join(a.run, 'raw', '%06d.json' % f)))
    if m['episode'] != cur:
        cur = m['episode']; J = E.load(os.path.join(epdir, 'ep_%03d.json' % cur)); scale = J['body']['scale']
        prims = [(p[0], p[1:4], p[4:7], p[7:10], p[10], p[11]) for p in J['prims']]
        r.set_scene(prims, [e['i'] for e in J['dyn']])
    k = m['step']
    cam = J['cam'][k]
    Rm = rot_matrix(*J['rot'][k]); Jw = J['feet'][k] + J['joints'][k] @ Rm
    caps = capsules_world(Jw, scale)
    out = os.path.join(a.run, 'raw', '%06d.whitebox.jpg' % f)
    if a.force or not os.path.exists(out) or f in checks:
        img = r.render(cam, caps, dyn=dyn_prims_at(prims, J['dyn'], k))
        futs.append(pool.submit(lambda im, p: Image.fromarray(im).save(p, quality=a.quality), img, out))
    if f in checks:
        cam_err.append(float(np.linalg.norm(np.array(m['camera_world_cm']) - cam[:3])))
        ids = r.render(cam, caps, mode='ids', dyn=dyn_prims_at(prims, J['dyn'], k))
        ue = np.asarray(Image.open(os.path.join(a.run, 'raw', '%06d.ids.png' % f)))
        agree.append(float((ids == ue).mean()))
        for c in (0, 1, 2, 3, 6, 7, 8, 10):
            A_, B_ = ids == c, ue == c
            u = (A_ | B_).sum()
            if u > 500: iou_acc.setdefault(c, []).append(float((A_ & B_).sum() / u))
        if len(agree) <= 6:
            pal = np.full((256, 3), 255, np.uint8)
            for c, col in {0: (70, 130, 230), 1: (150, 110, 60), 2: (200, 200, 200), 3: (230, 90, 60), 6: (240, 200, 40), 7: (255, 230, 0), 8: (120, 90, 70), 10: (255, 0, 255)}.items(): pal[c] = col
            diff = np.where((ids == ue)[..., None], pal[ue] // 2, np.array([255, 0, 0], np.uint8))
            os.makedirs(os.path.join(a.run, '_check'), exist_ok=True)
            Image.fromarray(np.concatenate([np.concatenate([np.asarray(Image.open(os.path.join(a.run, 'raw', '%06d.jpg' % f)).convert('RGB')), img], 1),
                                            np.concatenate([pal[ue], diff], 1)], 0)).resize((W, H)).save(os.path.join(a.run, '_check', 'align_%06d.jpg' % f), quality=85)
for x in futs: x.result()
summary = {'frames': n, 'secs': round(time.time() - t0, 1), 'fps': round(n / max(1e-3, time.time() - t0), 1)}
if checks:
    summary.update({'check_frames': len(checks), 'ids_pixel_agreement_mean': round(float(np.mean(agree)), 4), 'ids_pixel_agreement_min': round(float(np.min(agree)), 4),
                    'camera_pos_err_cm_max': round(float(np.max(cam_err)), 3), 'iou_by_class': {str(c): round(float(np.mean(v)), 4) for c, v in iou_acc.items()}})
json.dump(summary, open(os.path.join(a.run, 'whitebox_render.json'), 'w'), indent=1)
print(json.dumps(summary))
