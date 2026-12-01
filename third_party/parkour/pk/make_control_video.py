"""Engine-free control video: generate new rooftop worlds and render the whitebox first-person run (no UE needed).
usage: python -m pk.make_control_video --seed 123 --episodes 2 --out ctrl_dir [--style mediterranean] [--mp4] [--size 1280x704] [--backend egl]
Writes ctrl_dir/%06d.jpg (16 fps, the same renderer and camera model as the training whitebox), ctrl_dir/episodes/*.json
(scene + per-step state, i.e. the actions / camera that drive the world model) and optionally ctrl_dir/control.mp4."""
import argparse, json, os, time
import numpy as np
from PIL import Image
from .episode import body_for_run, make_episode, to_json
from .rig import Skeleton, capsules_world
from .motion import joints_world
from .render import WhiteboxRenderer
from .dynamics import dyn_prims_at

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=1); ap.add_argument('--episodes', type=int, default=1); ap.add_argument('--out', required=True)
ap.add_argument('--size', default='1280x704'); ap.add_argument('--stride', type=int, default=3); ap.add_argument('--backend'); ap.add_argument('--mp4', action='store_true'); ap.add_argument('--style', default='generic')
a = ap.parse_args()
W, H = (int(x) for x in a.size.split('x'))
os.makedirs(os.path.join(a.out, 'episodes'), exist_ok=True)
body = body_for_run(a.seed); sk = Skeleton.load(body['model'])
r = WhiteboxRenderer(W, H, backend=a.backend)
f, t0, frames = 0, time.time(), []
for k in range(a.episodes):
    course, st = make_episode(a.seed, k, body, sk, 48, a.stride, a.style)
    json.dump(to_json(k, a.seed, body, course, st), open(os.path.join(a.out, 'episodes', 'ep_%03d.json' % k), 'w'), separators=(',', ':'))
    r.set_scene(course.prims, [e['i'] for e in st['dyn']])
    for s in range(0, st['n'], a.stride):
        img = r.render(st['cam'][s], capsules_world(joints_world(st, s), body['scale']), dyn=dyn_prims_at(course.prims, st['dyn'], s))
        Image.fromarray(img).save(os.path.join(a.out, '%06d.jpg' % f), quality=95); f += 1
        if a.mp4: frames.append(img)
if a.mp4:
    import imageio.v2 as imageio
    imageio.mimwrite(os.path.join(a.out, 'control.mp4'), frames, fps=48 // a.stride, quality=8, macro_block_size=8)
print('frames', f, 'secs %.1f' % (time.time() - t0))
