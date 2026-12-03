"""Replay capture episodes in the native Python renderer and check alignment."""
from pathlib import Path
import argparse
import os
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'third_party/parkour')]
if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--software-egl',action='store_true')
    args,remaining=parser.parse_known_args()
    if args.software_egl:
        from unboundrun.egl import devices
        matches=[d for d in devices() if d['software']]
        if not matches:raise SystemExit('No Mesa software EGL device is available')
        os.environ['GLCONTEXT_DEVICE_INDEX']=str(matches[0]['index'])
    if '--backend' not in remaining:remaining.extend(['--backend','egl'])
    sys.argv=[sys.argv[0],*remaining]
    runpy.run_module('pk.render_run',run_name='__main__')
