"""Isolated local Qwen image worker; the video environment is unchanged."""
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import partial
from io import BytesIO
import json
import logging
import math
import os
from pathlib import Path
import time
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from PIL import Image, ImageOps

WEB=Path(__file__).resolve().parents[1]
load_dotenv(WEB.parent/'.env')
load_dotenv(WEB/'.env')
MODEL=Path(os.getenv('QWEN_MODEL_PATH',str(WEB.parent/'models/Qwen-Image-2.1-Turbo'))).expanduser()
if not MODEL.is_absolute():MODEL=WEB.parent/MODEL
MODEL_ID='Qwen/Qwen-Image-2.1-Turbo'
DEFAULT_REFERENCE=Path(os.getenv('QWEN_DEFAULT_REFERENCE',str(WEB.parent/'assets/reference.png')))
REVISION='fc13ba1986fcb905854dc8de2f52eee395f49b5b'
OUTPUT=WEB/'artifacts/qwen_first_frames'
OUTPUT.mkdir(parents=True,exist_ok=True)
log=logging.getLogger('qwen.local')
executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='qwen-gpu')
lock=asyncio.Lock()
pipeline=None
state={'status':'loading','configured':True,'provider':'local_qwen','model':MODEL_ID,'steps':8,
       'progress_step':0,'error':None}


async def gpu(fn,*args):
    return await asyncio.get_running_loop().run_in_executor(executor,partial(fn,*args))


def load_model():
    global pipeline
    import torch
    from diffusers import QwenImage21Pipeline
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    started=time.perf_counter()
    pipeline=QwenImage21Pipeline.from_pretrained(str(MODEL),dtype=torch.bfloat16,local_files_only=True)
    pipeline.to('cuda:0')
    pipeline.set_progress_bar_config(disable=True)
    pipeline.vae.enable_tiling()
    state.update(status='ready',load_seconds=time.perf_counter()-started,gpu=torch.cuda.get_device_name(0))
    log.info('Qwen ready in %.2fs',state['load_seconds'])


async def initialize():
    try:
        await gpu(load_model)
    except Exception:
        log.exception('Qwen model load failed')
        state.update(status='failed',error='Qwen 模型加载失败，请查看 qwen_server.log')


@asynccontextmanager
async def lifespan(app):
    task=asyncio.create_task(initialize())
    yield
    task.cancel()
    executor.shutdown(wait=False,cancel_futures=True)


app=FastAPI(lifespan=lifespan)


def decode(data):
    if not isinstance(data,str)or len(data)>16_000_000:
        raise ValueError('图片为空或超过 12 MB')
    raw=base64.b64decode(data.split(',',1)[-1],validate=True)
    image=Image.open(BytesIO(raw))
    if image.width*image.height>24_000_000:
        raise ValueError('图片像素过大')
    image=ImageOps.exif_transpose(image).convert('RGBA')
    background=Image.new('RGBA',image.size,'white')
    background.alpha_composite(image)
    return background.convert('RGB')


def make_prompt(style,has_portrait):
    prompt=('将 <image1> 白模场景渲染为一张清晰锐利、细节丰富的第三人称游戏截图。'
            '严格保持 <image1> 的摄像机位置、透视、构图、道路走向、建筑轮廓与深度、人物位置、大小和姿态。'
            f'只改变环境的材质、颜色和光照，目标视觉风格：{style}。'
            '保留可辨认的道路和建筑结构，曝光充足、细节清楚，避免过暗、模糊、雾化遮挡、文字、水印和拼贴。')
    if has_portrait:
        prompt+=(' <image2> 是一张白底、全身、正面的人物图，仅作为人物身份和服装参考。'
                 '依据图2的人物身份和服装，在图1白模人物的位置绘制游戏角色：人物背对镜头、面向街道尽头，摄像机只能看到后脑勺和后背，脸部完全不可见。'
                 '保持 <image1> 中人物的位置、占画面比例和身体姿势；不要复制 <image2> 的背景或正面构图。'
                 'Strict rear view of the character: back of head and back of jacket toward the camera, no visible face.')
    else:
        prompt+=' 将白模人物自然地渲染为与该游戏世界一致的角色，保留其轮廓、位置和姿态。'
    return prompt


def generate(scene,portrait,style,seed,mode=None):
    import torch
    reference_source='uploaded'if portrait is not None else 'training_default_player21'
    if portrait is None and mode != 'parkour':
        portrait=Image.open(DEFAULT_REFERENCE).convert('RGB')
    prompt=make_prompt(style,portrait is not None)
    if mode == 'parkour':
        prompt=('将 <image1> 白模场景渲染为清晰、细节丰富的第一人称屋顶跑酷游戏截图。'
                '严格保持摄像机透视、屋顶平台、通道、建筑轮廓、障碍物、距离和构图。'
                f'只改变材质、颜色和光照。目标风格：{style}。'
                '白模中的金色圆盘是可拾取金币，保持原尺寸和位置，渲染为悬浮金色硬币，不要画成轮胎或车轮。'
                '画面下方若有白色胶囊手臂或腿，保留其位置和姿态，渲染为第一人称角色的手臂或腿。'
                '第一人称视角，不添加第三人称人物，不改变地图，不添加文字、水印、边框。')
        reference_source='parkour_full_scene_no_character_reference'
    resolution=int(os.getenv('QWEN_IMAGE_RESOLUTION','1024'))
    ratio=scene.width/scene.height
    w=max(32,int(math.sqrt(resolution*resolution*ratio)//32)*32)
    h=max(32,int(math.sqrt(resolution*resolution/ratio)//32)*32)
    images=[scene]+([portrait]if portrait is not None else [])
    started=time.perf_counter()
    state.update(progress_step=0,generating=True)
    def progress(pipe,step,timestep,kwargs):
        state['progress_step']=step+1
        return kwargs
    try:
        with torch.inference_mode():
            output=pipeline(prompt=prompt,image=images,width=w,height=h,output_resolution=resolution,
                            true_cfg_scale=1.0,use_kv_cache=True,
                            generator=torch.Generator('cpu').manual_seed(seed),
                            callback_on_step_end=progress).images[0].convert('RGB')
        elapsed=time.perf_counter()-started
        job_id=uuid.uuid4().hex
        directory=OUTPUT/job_id
        directory.mkdir()
        scene.save(directory/'condition.png')
        if portrait is not None:
            portrait.save(directory/'reference.png')
        output.save(directory/'generated.png')
        fitted=ImageOps.fit(output,scene.size,Image.Resampling.LANCZOS)
        fitted.save(directory/'first_frame.png')
        metadata={'id':job_id,'status':'complete','provider':'local_qwen','model':MODEL_ID,'revision':REVISION,
                  'created_at':datetime.now(timezone.utc).isoformat(),'prompt':prompt,'style':style,
                  'seed':seed,'steps':len(pipeline.config.sample_sigmas),'sample_sigmas':pipeline.config.sample_sigmas,
                  'cfg':1.0,'prefix_kv_cache':True,'input_count':len(images),'size':list(output.size),
                  'reference_source':reference_source,
                  'first_frame_size':list(fitted.size),'elapsed_seconds':elapsed,
                  'peak_gpu_memory_gib':torch.cuda.max_memory_allocated()/1024**3,
                  'image':f'/artifacts/qwen_first_frames/{job_id}/first_frame.png'}
        (directory/'generation.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False))
        buffer=BytesIO();fitted.save(buffer,'PNG')
        state['last_generation_seconds']=elapsed
        return {**metadata,'prompt':prompt,'image_data':'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()}
    finally:
        state['generating']=False


@app.get('/health')
async def health():
    return {**state,'busy':lock.locked()}


@app.post('/generate')
async def generate_image(request: dict):
    if state['status']!='ready':
        raise HTTPException(503,state.get('error')or'本地 Qwen 正在加载，请稍后重试')
    if lock.locked():
        raise HTTPException(409,'另一张首帧正在生成，请稍后重试')
    style=request.get('style','')
    if not isinstance(style,str)or not style.strip()or len(style)>3000:
        raise HTTPException(400,'请输入风格描述（最多 3000 字）')
    try:
        scene=decode(request.get('scene'))
        portrait=decode(request['reference'])if request.get('reference')else None
        seed=int(request.get('seed',0))
    except (ValueError,OSError,TypeError)as exc:
        raise HTTPException(400,'图片或随机种子无效')from exc
    async with lock:
        try:
            return await gpu(generate,scene,portrait,style,seed,request.get('mode'))
        except Exception:
            log.exception('Qwen generation failed')
            raise HTTPException(500,'本地 Qwen 首帧生成失败，请查看 qwen_server.log')
