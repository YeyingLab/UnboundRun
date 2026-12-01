"""Index every finished parkour v3 production run (pk3_*) for upload with export_pk.py (frames.jsonl, actions, mouse, lane,
coins, joints, clips, episode files, meta, thumbnail). The whitebox frames were already rendered by the capture queue.
usage: post_pk3_pool.py RAWROOT DSROOT [WORKERS]"""
import os, sys, json, glob, re, time, subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
EXP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'export_pk.py')
TAG = re.compile(r'^(\d\d_.+?)_(pk3_[a-z]+_s\d+)$')


def one(d, ds):
    name = os.path.basename(d); m = TAG.match(name); out = os.path.join(ds, m.group(1), m.group(2)); t0 = time.time()
    if os.path.exists(os.path.join(out, 'meta.json')) and os.path.exists(os.path.join(out, 'thumb.jpg')): return name, 'skip', 0
    if not os.path.exists(os.path.join(d, 'whitebox_render.json')): return name, 'NO WHITEBOX', 0
    r = subprocess.run([sys.executable, EXP, d, out], capture_output=True, text=True)
    return name, ('done' if r.returncode == 0 else 'FAILED ' + r.stderr[-600:]), time.time() - t0


if __name__ == '__main__':
    raw, ds = sys.argv[1], sys.argv[2]; workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    runs = []
    for d in sorted(glob.glob(os.path.join(raw, '*'))):
        if not TAG.match(os.path.basename(d)): continue
        try: ok = json.load(open(os.path.join(d, 'capture_result.json'))).get('ok')
        except Exception: ok = False
        if ok: runs.append(d)
    print(time.strftime('%H:%M:%S'), len(runs), 'runs', flush=True)
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(one, d, ds) for d in runs]
        for k, f in enumerate(as_completed(futs)):
            name, st, sec = f.result(); print(time.strftime('%H:%M:%S'), f'{k + 1}/{len(runs)}', name, st, f'{sec:.0f}s', flush=True)
