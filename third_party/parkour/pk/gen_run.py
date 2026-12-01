"""Generate the episode files for one capture run.
usage: python -m pk.gen_run --out DIR --seed S --frames F [--scene 03_x | --style desert] [--stride 3] [--sim-hz 48]"""
import argparse, json, os, sys, time
from .episode import body_for_run, make_episode, to_json
from .rig import Skeleton

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True); ap.add_argument('--seed', type=int, required=True); ap.add_argument('--frames', type=int, required=True)
ap.add_argument('--stride', type=int, default=3); ap.add_argument('--style', default='generic'); ap.add_argument('--scene', default=''); ap.add_argument('--sim-hz', type=int, default=48); ap.add_argument('--extra', type=int, default=1)
a = ap.parse_args()
from .dress import SCENE_STYLE
if a.scene and a.style == 'generic': a.style = SCENE_STYLE.get(a.scene[:2], 'generic')
os.makedirs(a.out, exist_ok=True)
body = body_for_run(a.seed)
sk = Skeleton.load(body['model'])
frames, k, t0 = 0, 0, time.time()
info = []
while True:
    course, state = make_episode(a.seed, k, body, sk, a.sim_hz, a.stride, a.style)
    J = to_json(k, a.seed, body, course, state, a.sim_hz)
    with open(os.path.join(a.out, 'ep_%03d.json' % k), 'w') as f:
        json.dump(J, f, separators=(',', ':'))
    nf = (state['n'] + a.stride - 1) // a.stride
    info.append({'episode': k, 'seed': course.seed, 'steps': state['n'], 'frames': nf, 'prims': len(course.prims), 'segments': len(course.segs)})
    frames += nf; k += 1
    if frames >= a.frames:
        if a.extra <= 0: break
        a.extra -= 1
json.dump({'run_seed': a.seed, 'style': a.style, 'body': body, 'episodes': info, 'frames_covered': frames}, open(os.path.join(a.out, 'run.json'), 'w'), indent=1)
print('episodes', k, 'frames', frames, 'body', body, 'secs %.1f' % (time.time() - t0))
