"""Generate NEW courses with the exact engine-free package shipped with the training set."""
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from collections import OrderedDict
import multiprocessing
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys
import os
from .config import ROOT, path
from .course_plan import load_plan, save_plan, compile_episode, annotate_native_skills

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Response

DATASET = path('PARKOUR_DATA', ROOT / 'data/GameCrafter-Parkour-v3')
SOURCE = path('PARKOUR_GENERATOR_PATH', ROOT / 'third_party/parkour')
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
from pk.episode import body_for_run, make_episode, to_json
from pk.rig import CAPSULES, JI
from pk.dress import STYLES

router = APIRouter()
pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='parkour-course')
generator_pool = None
episodes = OrderedDict()
pending_episodes = {}
slots = asyncio.Semaphore(4)
source_hash = hashlib.sha256(b''.join((SOURCE/'pk'/name).read_bytes() for name in
    ['world.py','world_base.py','dress.py','motion.py','rig.py','dynamics.py','episode.py'])).hexdigest()


def generation_executor():
    # EGL children only consume compiled courses; do not create unused process
    # queues/semaphores in them, especially when a driver timeout needs a kill.
    global generator_pool
    if generator_pool is None:
        generator_pool = ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn'))
    return generator_pool


def pack(values, dtype='<f4'):
    return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode('ascii')


def browser_episode(j, controller=False):
    keys = ['format','episode','run_seed','seed','style','sim_hz','steps','duration_s','body',
            'move_names','joint_names','segments','obstacles','info','events','dyn_events','dyn']
    result = {key:j[key] for key in keys}
    result['plan_id'] = j.get('plan_id', '')
    result['packed'] = {name:pack(j[name], '|u1' if name=='move' else '<f4')
                        for name in ['prims','cam','joints','feet','rot','lane','score','move'] if not (controller and name=='prims')}
    if controller:
        result['dynamic_prims']=[[entry['i'],j['prims'][entry['i']]]for entry in j['dyn']]
    result['primitive_count'] = len(j['prims'])
    result['capsules'] = [[JI[a],JI[b],r*j['body']['scale']]for a,b,r in CAPSULES]
    result['generator'] = 'GameCrafter-Parkour-v3/code/pk' + (' (agent plan)' if result['plan_id'] else ' (native)')
    result['source_sha256'] = source_hash
    result['source_size'] = [1280,704]
    return result


def make_native(seed, index, style, plan_id=''):
    if plan_id:
        plan = load_plan(plan_id)
        if plan['style'] != style:
            raise ValueError('建筑样式与地图计划不一致')
        result = compile_episode(seed, index, plan)
        result['plan_id'] = plan_id
        return result
    body = body_for_run(seed)
    course,state = make_episode(seed,index,body,style=style)
    return annotate_native_skills(to_json(index,seed,body,course,state))


@lru_cache(maxsize=6)
def native_episode(seed,index,style,plan_id=''):
    # Synchronous fallback is used by offline renderer validation only.
    key=(seed,index,style,plan_id)
    if key in episodes:return episodes[key]
    return make_native(seed,index,style,plan_id)


async def ensure_episode(seed,index,style,plan_id=''):
    key=(int(seed),int(index),style,plan_id)
    if not 0<=key[0]<=4294967295 or not 0<=key[1]<=1000000 or style not in STYLES:
        raise ValueError('关卡标识无效')
    if plan_id:
        load_plan(plan_id)
    if key in episodes:
        episodes.move_to_end(key);return episodes[key]
    if key not in pending_episodes:
        pending_episodes[key]=asyncio.get_running_loop().run_in_executor(generation_executor(),make_native,*key)
    try:
        result=await asyncio.shield(pending_episodes[key])
        episodes[key]=result;episodes.move_to_end(key)
        while len(episodes)>8:episodes.popitem(last=False)
        return result
    finally:
        if key in pending_episodes and pending_episodes[key].done():pending_episodes.pop(key,None)


async def commit_plan(plan, seed, index):
    """Publish a plan only after its target episode has actually compiled."""
    episode = await asyncio.get_running_loop().run_in_executor(generation_executor(), compile_episode, seed, index, plan)
    plan_id = await asyncio.to_thread(save_plan, plan)
    episode['plan_id'] = plan_id
    key = (seed, index, plan['style'], plan_id)
    episodes[key] = episode
    episodes.move_to_end(key)
    while len(episodes) > 8:
        episodes.popitem(last=False)
    return plan_id, episode


@lru_cache(maxsize=6)
def generate(seed, index, style, controller=False, plan_id=''):
    result = browser_episode(native_episode(seed,index,style,plan_id),controller)
    return gzip.compress(json.dumps(result,separators=(',',':')).encode(),compresslevel=1)


@router.get('/api/course')
async def course(seed: int=Query(339040960,ge=0,le=4294967295),
                 index: int=Query(0,ge=0,le=1000000), style: str='mediterranean', controller:bool=False,
                 plan_id: str=Query('', max_length=24)):
    if style not in STYLES:
        raise HTTPException(400,'未知的训练集建筑样式')
    async with slots:
        try:
            await ensure_episode(seed,index,style,plan_id)
            payload = await asyncio.get_running_loop().run_in_executor(pool,generate,seed,index,style,controller,plan_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    return Response(payload,media_type='application/json',headers={
        'Content-Encoding':'gzip','Cache-Control':'private, max-age=300',
        'X-Parkour-Generator':source_hash[:16]})
