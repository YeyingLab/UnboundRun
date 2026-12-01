"""Portable entry point for the original 48 Hz procedural episode generator."""
from pathlib import Path
import runpy
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'third_party/parkour'))
if __name__=='__main__':runpy.run_module('pk.gen_run',run_name='__main__')
