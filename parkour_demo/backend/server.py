"""Local Three.js UI + resident GPU worker + ordered WebSocket video chunks."""
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import partial
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import struct
import subprocess
import time
import uuid
import httpx

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request
from starlette.datastructures import UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .engine import GraphEngine, PipelineEngine, PROFILES, CHECKPOINT, ROOT, fit_image
from .whitebox import render_frames,render_status,close_render_worker
from .wire import packet as binary_packet
from .game_result import game_result
from web_demo.backend.local_image import LocalImage
from unboundrun.memory import (policy_name,prepare_session,attach_memory,close_session,
                            push as memory_push,model_step as memory_model_step,memory_metrics)

WEB = ROOT / 'parkour_demo'
load_dotenv(WEB / '.env')
PIPELINE = os.getenv('PARKOUR_PIPELINE', '0') == '1'
MEMORY_POLICY = policy_name()
ResidentEngine = PipelineEngine if PIPELINE else GraphEngine
if PIPELINE and MEMORY_POLICY!='fifo19':
    from .fast_pipeline import FastMemoryPipelineEngine
    ResidentEngine = FastMemoryPipelineEngine
if PIPELINE:
    PROFILES = {name: PROFILES[name] for name in ('native', 'fast')}
if MEMORY_POLICY in ('fast','cached'):
    PROFILES = {'native':PROFILES['native']}
ARTIFACTS = WEB / 'artifacts'
ARTIFACTS.mkdir(exist_ok=True)
(ROOT/'web_demo/artifacts/qwen_first_frames').mkdir(parents=True, exist_ok=True)
log = logging.getLogger('wan.live')
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='wan-gpu')
image_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix='wan-jpeg')
encode_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='parkour-encode')
decode_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='parkour-decode')
engine = None
state = {'status': 'loading', 'error': None}
session_lock = asyncio.Lock()
image_generator = LocalImage()
jobs = {}
job_tasks = set()


async def gpu(fn, *args, **kwargs):
    return await asyncio.get_running_loop().run_in_executor(executor, partial(fn, *args, **kwargs))


async def load_engine():
    global engine
    if os.getenv('PARKOUR_WHITEBOX_ONLY', '0') == '1':
        state.update(status='whitebox_only', error=None)
        return
    try:
        engine = await gpu(ResidentEngine, os.getenv('WAN_DEVICE', 'cuda:0'))
        if os.getenv('WAN_WARMUP', '1') == '1':
            state['status'] = 'warming'
            def warmup():
                import torch
                for profile,size in PROFILES.items():
                    state['warmup_profile'] = profile
                    image = Image.new('RGB', size, '#bfc4c4')
                    engine.start(image,image,profile=profile)
                    frames = np.repeat(np.asarray(image)[None],4,axis=0)
                    for step in range(24):
                        engine.push(frames)
                        state['warmup_step'] = step+1
                    engine.close()
                    for device in (engine.device, getattr(engine, 'encode_device', engine.device),
                                   getattr(engine, 'decode_device', engine.device)):
                        with torch.cuda.device(device):
                            torch.cuda.empty_cache()
            await gpu(warmup)
        state.update(status='ready', load_seconds=engine.load_seconds)
        log.info('Parkour Stage 3 step500 ready in %.1fs', engine.load_seconds)
    except Exception:
        state.update(status='failed', error='模型加载失败，请查看服务端日志。')
        log.exception('Model load failed')


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(load_engine())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task,return_exceptions=True)
        await asyncio.to_thread(close_render_worker)
        executor.shutdown(wait=False, cancel_futures=True)
        image_executor.shutdown(wait=False, cancel_futures=True)
        encode_executor.shutdown(wait=False, cancel_futures=True)
        decode_executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(lifespan=lifespan)
from .courses import router as course_router
app.include_router(course_router)
from .world_agent import router as agent_router
app.include_router(agent_router)


def decode_image(data):
    if not isinstance(data, str) or len(data) > 16_000_000:
        raise ValueError('图片为空或超过 12 MB')
    try:
        raw = base64.b64decode(data.split(',', 1)[-1], validate=True)
        image = Image.open(BytesIO(raw))
        if image.width * image.height > 24_000_000:
            raise ValueError('图片像素过大')
        image.load()
        return ImageOps.exif_transpose(image).convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError('无法读取图片') from exc


def png_data(image):
    buf = BytesIO()
    image.save(buf, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def jpeg_data(frame):
    return base64.b64encode(jpeg_bytes(frame)).decode()


def jpeg_bytes(frame):
    buf = BytesIO()
    Image.fromarray(frame).save(buf, 'JPEG', quality=88)
    return buf.getvalue()


def webp_bytes(frame):
    buf=BytesIO()
    Image.fromarray(frame).save(buf,'WEBP',quality=82,method=2)
    return buf.getvalue()


def unpack_chunk(data, size):
    if len(data) < 16 or len(data) > 8_000_000:
        raise ValueError('帧数据长度不正确')
    lengths = struct.unpack('!4I', data[:16])
    if not all(0 < n <= 2_000_000 for n in lengths) or sum(lengths)+16 != len(data):
        raise ValueError('每个 chunk 必须包含四帧 JPEG')
    result, cursor = [], 16
    for length in lengths:
        im = Image.open(BytesIO(data[cursor:cursor+length]))
        if im.size != size:
            raise ValueError('视频帧分辨率与当前会话不一致')
        result.append(np.asarray(im.convert('RGB')))
        cursor += length
    return np.stack(result)


class Recording:
    def __init__(self, profile, first, condition, reference):
        self.id = uuid.uuid4().hex
        self.path = ARTIFACTS / self.id
        self.path.mkdir()
        self.size = PROFILES[profile]
        self.frames = 0
        self.timings = []
        self.closed = False
        first.save(self.path/'first_frame.png')
        condition.save(self.path/'condition_first_frame.png')
        if reference is not None:
            reference.save(self.path/'reference.png')
        self.processes = {}
        self.logs = []
        for name in ('whitebox', 'generated'):
            err = open(self.path/f'{name}.ffmpeg.log', 'wb')
            self.logs.append(err)
            w,h = self.size
            self.processes[name] = subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y',
                '-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','40','-i','pipe:0',
                '-an','-c:v','libx264','-preset','veryfast','-crf','21','-pix_fmt','yuv420p',
                '-threads','2','-movflags','+faststart',str(self.path/f'{name}.mp4')],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)

    def append(self, condition, generated, timing=None):
        if len(condition) != len(generated):
            raise ValueError('Condition/output frame counts differ')
        for name, frames in (('whitebox', condition), ('generated', generated)):
            self.processes[name].stdin.write(np.ascontiguousarray(frames).tobytes())
        self.frames += len(generated)
        if timing is not None:
            self.timings.append(timing)

    def finish(self, status='complete'):
        if self.closed:
            return self.info
        self.closed = True
        for process in self.processes.values():
            process.stdin.close()
        failures = []
        for name, process in self.processes.items():
            try:
                if process.wait(timeout=30) != 0:
                    failures.append(name)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                failures.append(name)
        for f in self.logs:
            f.close()
        self.info = dict(id=self.id, status='failed' if failures else status,
                         created_at=datetime.now(timezone.utc).isoformat(), checkpoint=str(CHECKPOINT),
                         denoise_timesteps=[1000,250], fps=40, frames=self.frames,
                         duration_seconds=self.frames/40, size=list(self.size),
                         videos={k:f'/artifacts/{self.id}/{k}.mp4' for k in self.processes},
                         mean_model_fps=(4*len(self.timings)/sum(t['total_ms']/1000 for t in self.timings)) if self.timings else None,
                         timings=self.timings, encoder_failures=failures)
        self.info['game'] = getattr(self, 'game', None)
        self.info['client_performance'] = getattr(self, 'client_performance', [])
        self.info['cuda_graph'] = os.getenv('PARKOUR_CUDA_GRAPH', '1') == '1'
        self.info['interpolation'] = False
        self.info['pipeline'] = PIPELINE
        self.info['metric_mode'] = 'pipeline_stage_capacity' if PIPELINE else 'sequential_latency'
        self.info['reference_mix'] = float(os.getenv('PARKOUR_REF_MIX', '0'))
        self.info['reference_mix_max_t'] = 250
        self.info['reference_mix_commit'] = False
        self.info['whitebox_backend_final'] = render_status()
        (self.path/'session.json').write_text(json.dumps(self.info,indent=2))
        return self.info


@app.get('/api/status')
async def status():
    renderer=render_status()
    return {**state, 'busy': session_lock.locked(), 'checkpoint': 'Parkour Stage 3 · step500',
            'denoise_timesteps': [1000,250], 'capture_fps':40, 'profiles': PROFILES,
            'pipeline': PIPELINE, 'memory_policy':MEMORY_POLICY,
            'whitebox_render': 'server_software' if renderer['software'] else 'server_gpu',
            'whitebox_backend':renderer,
            'stream_protocols': ['jpeg-v1','binary-jpeg-v2','binary-images-v2'],
            'reference_mix': float(os.getenv('PARKOUR_REF_MIX', '0')),
            'image_generator':await image_generator.status()}


async def pipeline_live(ws, profile, recording, binary=False, codec='jpeg'):
    """Bounded ordered producer → encoder → DiT → decoder/record/send."""
    queues = [asyncio.Queue(maxsize=2) for _ in range(4)]
    loop = asyncio.get_running_loop()
    stopped = False
    from collections import deque
    returned=deque(maxlen=30)

    async def receive():
        nonlocal stopped
        while True:
            item = await asyncio.wait_for(ws.receive(), timeout=120)
            if item['type'] == 'websocket.disconnect':
                break
            received=time.perf_counter()
            render_ms=0.
            geometry=None
            if item.get('text'):
                control = json.loads(item['text'])
                if control.get('type')=='stop':
                    recording.game['result'] = game_result(control.get('result'))
                    stopped = True
                    break
                if control.get('type')=='telemetry':
                    report=control.get('report',{})
                    if not isinstance(report,dict) or len(json.dumps(report))>12000:raise ValueError('性能报告无效')
                    recording.client_performance=getattr(recording,'client_performance',[])[-299:]+[report]
                    continue
                if control.get('type')!='poses':raise ValueError('不支持的控制命令')
                if len(control.get('frames',[]))!=4:raise ValueError('需要四个连续玩家姿态')
                if MEMORY_POLICY!='fifo19':
                    frames,geometry,render_ms=await render_frames(control['frames'],PROFILES[profile],with_geometry=True)
                else:
                    frames,render_ms=await render_frames(control['frames'],PROFILES[profile])
            elif item.get('bytes'):
                if MEMORY_POLICY!='fifo19':
                    raise ValueError('Visibility memory requires server-rendered engine poses; use PARKOUR_MEMORY=fifo19 for image-only input')
                frames = await asyncio.to_thread(unpack_chunk, item['bytes'], PROFILES[profile])
            else:
                raise ValueError('需要四帧二进制图像数据')
            await queues[0].put((frames, geometry, received, render_ms))
        await queues[0].put(None)

    async def encode():
        while (item := await queues[0].get()) is not None:
            frames, geometry, received, render_ms = item
            ck, em = await loop.run_in_executor(encode_executor, engine.encode_step, frames)
            await queues[1].put((frames, geometry, received, ck, em, render_ms))
        await queues[1].put(None)

    async def model():
        while (item := await queues[1].get()) is not None:
            frames, geometry, received, ck, em, render_ms = item
            def step():
                x, dm, index = memory_model_step(engine,ck,geometry)
                return x, dm, index, memory_metrics(engine)
            x, dm, index, memory = await gpu(step)
            await queues[2].put((frames, received, x, em, dm, index, render_ms, memory))
        await queues[2].put(None)

    async def decode():
        while (item := await queues[2].get()) is not None:
            frames, received, x, em, dm, index, render_ms, memory = item
            pixels, dec = await loop.run_in_executor(decode_executor, engine.decode_step, x)
            await queues[3].put((frames, received, pixels, em, dm, dec, index, render_ms, memory))
        await queues[3].put(None)

    async def record_send():
        while (item := await queues[3].get()) is not None:
            frames, received, pixels, em, dm, dec, index, render_ms, memory = item
            end_to_end = (time.perf_counter()-received)*1000
            # Capacity is the measured busiest GPU stage, while actual network
            # throughput and end-to-end latency are reported separately.
            cycle = max(em, dm, dec)
            timing = dict(encode_ms=em, dit_ms=dm, decode_ms=dec,
                total_ms=cycle, model_fps=4000/cycle, latent_index=index,
                sequential_model_ms=em+dm+dec, end_to_end_model_ms=end_to_end,
                metric_mode='pipeline_stage_capacity', whitebox_render_ms=render_ms, **memory)
            start = recording.frames
            post = time.perf_counter()
            await asyncio.to_thread(recording.append, frames, pixels, timing)
            encoder=webp_bytes if binary and codec=='webp' else jpeg_bytes if binary else jpeg_data
            encoded = await asyncio.gather(*(loop.run_in_executor(image_executor,encoder,f) for f in pixels))
            preview=b''
            if binary:
                # The small live whitebox preview needs one frame per group.
                def small_preview():
                    image=Image.fromarray(frames[-1]);image.thumbnail((320,192));buf=BytesIO();image.save(buf,'JPEG',quality=80);return buf.getvalue()
                preview=await loop.run_in_executor(image_executor,small_preview)
            post_ms = (time.perf_counter()-post)*1000
            timing['server_ms'] = max(render_ms, em, dm, dec, post_ms)
            timing['server_fps'] = 4000/timing['server_ms']
            timing['request_latency_ms'] = (time.perf_counter()-received)*1000
            returned.append(time.perf_counter())
            timing['actual_output_fps']=(len(returned)-1)*4/(returned[-1]-returned[0]) if len(returned)>1 else 0.
            send_start=time.perf_counter()
            if binary:
                await ws.send_bytes(binary_packet({'type':'chunk','start_frame':start,'mime':'image/webp'if codec=='webp'else'image/jpeg','metrics':timing},encoded,preview))
            else:
                await ws.send_json({'type':'chunk', 'start_frame':start, 'frames':encoded, 'metrics':timing})
            timing['socket_send_ms']=(time.perf_counter()-send_start)*1000

    try:
        async with asyncio.TaskGroup() as group:
            for stage in (receive, encode, model, decode, record_send):
                group.create_task(stage())
    finally:
        # Cancellation does not interrupt a CUDA worker. Drain outstanding work
        # before the caller releases any per-session feature/KV caches.
        await asyncio.gather(*(loop.run_in_executor(pool, lambda: None)
                               for pool in (executor, encode_executor, decode_executor)))
    if stopped:
        info = await asyncio.to_thread(recording.finish)
        await ws.send_json({'type':'complete', **info})


@app.post('/api/whitebox/frame')
async def whitebox_frame(request:dict):
    profile=request.get('profile','native')
    if profile not in PROFILES:raise HTTPException(400,'分辨率配置无效')
    try:
        frames,ms=await render_frames([request['pose']],PROFILES[profile])
        return {'image':await asyncio.to_thread(png_data,Image.fromarray(frames[0])),'render_ms':ms}
    except (ValueError,KeyError,TypeError)as exc:raise HTTPException(400,'白模姿态无效')from exc


@app.websocket('/api/whitebox/live')
async def whitebox_live(ws:WebSocket):
    await ws.accept();frames_count=1
    try:
        request=await asyncio.wait_for(ws.receive_json(),60)
        profile=request.get('profile','native')
        if profile not in PROFILES:raise ValueError('分辨率配置无效')
        first,ms=await render_frames([request['pose']],PROFILES[profile])
        await ws.send_json({'type':'ready','first_frame':jpeg_data(first[0]),'initialize_ms':ms})
        while True:
            request=await asyncio.wait_for(ws.receive_json(),120)
            if request.get('type')=='stop':
                await ws.send_json({'type':'complete','frames':frames_count,'duration_seconds':(frames_count-1)/40,'videos':{},'preview_only':True,'result':game_result(request.get('result'))});break
            if request.get('type')=='telemetry':continue
            if request.get('type')!='poses' or len(request.get('frames',[]))!=4:raise ValueError('需要四个连续玩家姿态')
            start=time.perf_counter();images,ms=await render_frames(request['frames'],PROFILES[profile])
            encoded=await asyncio.gather(*(asyncio.get_running_loop().run_in_executor(image_executor,webp_bytes,f)for f in images))
            metrics=dict(whitebox_render_ms=ms,request_latency_ms=(time.perf_counter()-start)*1000,preview_only=True)
            await ws.send_bytes(binary_packet({'type':'chunk','start_frame':frames_count,'mime':'image/webp','metrics':metrics},encoded))
            frames_count+=4
    except (WebSocketDisconnect,asyncio.TimeoutError):pass
    except Exception:
        log.exception('Whitebox preview failed')
        try:await ws.send_json({'type':'error','message':'白模渲染失败，请重试'})
        except Exception:pass
    finally:
        try:await ws.close()
        except Exception:pass


@app.post('/api/first-frame')
async def first_frame(request: dict):
    style = request.get('style', '').strip()
    if not style or len(style)>3000:
        raise HTTPException(400, '请输入风格描述（最多 3000 字）')
    try:
        scene = decode_image(request.get('scene'))
        portrait = None
        result = await image_generator.generate(scene, portrait, style, request.get('seed',0), mode='parkour')
        return {**result,'saved_image':result['image'],'image':result['image_data'],'image_data':None}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.ConnectTimeout:
        raise HTTPException(502, '本地 Qwen 服务连接超时，请检查图像服务状态。')
    except Exception:
        log.exception('Local Qwen call failed')
        raise HTTPException(502, '本地 Qwen 服务调用失败，请查看 qwen_server.log。')


@app.websocket('/api/live')
async def live(ws: WebSocket):
    await ws.accept()
    if state['status'] != 'ready' or session_lock.locked():
        await ws.send_json({'type':'error', 'message':'模型正在加载或被另一会话占用，请稍后重试。'})
        await ws.close(code=1013)
        return
    recording = None
    async with session_lock:
        try:
            request = await asyncio.wait_for(ws.receive_json(), timeout=60)
            if request.get('type') != 'start':
                raise ValueError('请先初始化会话')
            profile = request.get('profile','native')
            if profile not in PROFILES:
                raise ValueError('分辨率配置无效')
            first = fit_image(decode_image(request.get('first_frame')), PROFILES[profile])
            condition = fit_image(decode_image(request.get('condition')), PROFILES[profile])
            reference = decode_image(request['reference']) if request.get('reference') else None
            seed = int(request.get('seed',0))
            t0 = time.perf_counter()
            await gpu(prepare_session,engine)
            pixels = await gpu(engine.start, first, condition, reference, profile, seed)
            await gpu(attach_memory,engine,MEMORY_POLICY)
            recording = Recording(profile, first, condition, reference)
            recording.game = {'map_seed': request.get('map_seed'), 'mode': request.get('mode'),
                              'map_plan_id': request.get('map_plan_id'),
                              'map_style':request.get('map_style'), 'render_location':request.get('render_location','browser'),
                              'transport':request.get('transport','jpeg-v1'),
                              'stream_codec':request.get('codec','jpeg'),
                              'coin_goal':request.get('coin_goal'),
                              'capture_fps': 40, 'reference': 'fixed full RGB first frame',
                              'memory_policy':MEMORY_POLICY}
            await gpu(recording.append, np.asarray(condition)[None], pixels)
            await ws.send_json({'type':'ready', 'session_id':recording.id, 'first_frame':jpeg_data(pixels[0]),
                                'initialize_ms':(time.perf_counter()-t0)*1000})
            if PIPELINE:
                await pipeline_live(ws, profile, recording,binary=request.get('transport')in('binary-jpeg-v2','binary-images-v2'),codec=request.get('codec','jpeg'))
                return
            while True:
                message = await asyncio.wait_for(ws.receive(), timeout=120)
                if message['type'] == 'websocket.disconnect':
                    break
                geometry=None
                if message.get('text'):
                    control = json.loads(message['text'])
                    if control.get('type')=='stop':
                        recording.game['result'] = game_result(control.get('result'))
                        info = await gpu(recording.finish)
                        await ws.send_json({'type':'complete', **info})
                        break
                    if control.get('type')=='telemetry':
                        continue
                    if control.get('type')!='poses' or len(control.get('frames',[]))!=4:
                        raise ValueError('Expected four consecutive engine poses')
                    received=time.perf_counter()
                    if MEMORY_POLICY!='fifo19':
                        frames,geometry,_=await render_frames(control['frames'],PROFILES[profile],with_geometry=True)
                    else:
                        frames,_=await render_frames(control['frames'],PROFILES[profile])
                elif message.get('bytes'):
                    if MEMORY_POLICY!='fifo19':
                        raise ValueError('Visibility memory requires engine poses; select fifo19 for image-only input')
                    received=time.perf_counter()
                    frames = await asyncio.to_thread(unpack_chunk, message['bytes'], PROFILES[profile])
                else:
                    raise ValueError('Expected engine poses or four binary images')
                pixels, timing = await gpu(memory_push, engine, frames, geometry)
                start = recording.frames
                await gpu(recording.append, frames, pixels, timing)
                # Pillow's JPEG encoder releases the GIL. Encode this group in
                # parallel while retaining frame order in the response.
                loop = asyncio.get_running_loop()
                binary = request.get('transport') in ('binary-jpeg-v2','binary-images-v2')
                codec = request.get('codec','jpeg')
                encoder = webp_bytes if binary and codec=='webp' else jpeg_bytes if binary else jpeg_data
                encoded = await asyncio.gather(*(loop.run_in_executor(image_executor,encoder,f) for f in pixels))
                timing['server_ms'] = (time.perf_counter()-received)*1000
                timing['server_fps'] = 4000 / timing['server_ms']
                if binary:
                    preview = await loop.run_in_executor(image_executor,jpeg_bytes,frames[-1])
                    await ws.send_bytes(binary_packet({'type':'chunk','start_frame':start,
                        'mime':'image/webp' if codec=='webp' else 'image/jpeg','metrics':timing},encoded,preview))
                else:
                    await ws.send_json({'type':'chunk', 'start_frame':start, 'frames':encoded, 'metrics':timing})
        except (WebSocketDisconnect, asyncio.TimeoutError):
            pass
        except ValueError as exc:
            await ws.send_json({'type':'error','message':str(exc)})
        except Exception:
            log.exception('Live inference failed')
            try:
                await ws.send_json({'type':'error','message':'推理失败，请查看服务端日志。'})
            except Exception:
                pass
        finally:
            if recording and not recording.closed:
                await gpu(recording.finish, 'interrupted')
            if engine is not None:
                await gpu(close_session,engine)
            try:
                await ws.close()
            except Exception:
                pass


def render_uploaded_video(job_id, source, first, reference, profile):
    size = PROFILES[profile]
    w,h = size
    # Same 40fps temporal convention as live capture; aspect-preserving crop.
    cmd = ['ffmpeg','-v','error','-i',str(source),'-vf',
           f'fps=40,scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}',
           '-an','-t','300','-f','rawvideo','-pix_fmt','rgb24','-threads','2','pipe:1']
    error_path = source.with_suffix('.ffmpeg.log')
    record = None
    with open(error_path,'wb') as err:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        def read_frame():
            raw = bytearray()
            required = w*h*3
            while len(raw)<required:
                chunk = process.stdout.read(required-len(raw))
                if not chunk:
                    break
                raw.extend(chunk)
            if not raw:
                return None
            if len(raw)!=required:
                raise ValueError('视频解码得到不完整的画面')
            return np.frombuffer(raw,np.uint8).reshape(h,w,3).copy()
        try:
            frame0 = read_frame()
            if frame0 is None:
                raise ValueError('上传视频没有可解码的画面')
            condition = Image.fromarray(frame0)
            first = fit_image(first, size)
            # Uploaded videos carry no engine geometry. Discard pointers from
            # any previous live session, then use the original FIFO path.
            prepare_session(engine)
            pixels = engine.start(first, condition, reference, profile)
            record = Recording(profile, first, condition, reference)
            record.append(frame0[None], pixels)
            jobs[job_id].update(status='running',message='渲染中',frames=1)
            while True:
                frames=[]
                for _ in range(4):
                    frame=read_frame()
                    if frame is None:
                        break
                    frames.append(frame)
                if not frames:
                    break
                valid=len(frames)
                while len(frames)<4:
                    frames.append(frames[-1])
                pixels,timing=engine.push(np.stack(frames))
                record.append(np.stack(frames[:valid]),pixels[:valid],timing)
                jobs[job_id].update(frames=record.frames)
                if valid<4:
                    break
            process.stdout.close()
            if process.wait(timeout=30)!=0:
                raise ValueError('上传视频解码失败')
            info=record.finish()
            jobs[job_id].update(info,message='渲染完成')
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if record and not record.closed:
                record.finish('interrupted')
            close_session(engine)


async def video_job(job_id, source, first, reference, profile):
    try:
        await gpu(render_uploaded_video, job_id, source, first, reference, profile)
    except Exception as exc:
        log.exception('Uploaded video inference failed')
        jobs[job_id].update(status='failed',message=str(exc) if isinstance(exc,ValueError) else '推理失败，请查看服务端日志。')
    finally:
        source.unlink(missing_ok=True)
        session_lock.release()


@app.post('/api/video')
async def video(request: Request):
    # Base64 PNG first frames can exceed Starlette's default 1MB text-part cap.
    async with request.form(max_files=1,max_fields=5,max_part_size=16_000_000) as form:
        upload=form.get('video')
        if not isinstance(upload,UploadFile):
            raise HTTPException(400,'请选择白模视频文件')
        return await accept_video_upload(upload,form.get('first_frame'),form.get('reference'),form.get('profile','native'))


async def accept_video_upload(video, first_frame, reference, profile):
    if state['status']!='ready' or session_lock.locked():
        raise HTTPException(409,'模型正在加载或被另一会话占用')
    if profile not in PROFILES:
        raise HTTPException(400,'分辨率配置无效')
    try:
        first=decode_image(first_frame)
        portrait=decode_image(reference) if reference else None
    except ValueError as exc:
        raise HTTPException(400,str(exc)) from exc
    await session_lock.acquire()
    job_id=uuid.uuid4().hex
    uploads=ARTIFACTS/'uploads'
    uploads.mkdir(exist_ok=True)
    source=uploads/f'{job_id}.video'
    try:
        length=0
        with source.open('wb') as out:
            while chunk:=await video.read(1024*1024):
                length+=len(chunk)
                if length>300*1024*1024:
                    raise HTTPException(413,'视频请控制在 300 MB 内；每次最多处理 5 分钟')
                out.write(chunk)
        jobs[job_id]={'id':job_id,'status':'queued','frames':0,'message':'准备渲染'}
        task=asyncio.create_task(video_job(job_id,source,first,portrait,profile))
        job_tasks.add(task)
        task.add_done_callback(job_tasks.discard)
        return {'id':job_id,'status':'queued'}
    except BaseException:
        session_lock.release()
        source.unlink(missing_ok=True)
        raise


@app.get('/api/jobs/{job_id}')
async def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404,'未找到任务')
    return jobs[job_id]


app.mount('/vendor', StaticFiles(directory=ROOT/'web_demo/frontend/vendor'), name='vendor')
app.mount('/artifacts/qwen_first_frames', StaticFiles(directory=ROOT/'web_demo/artifacts/qwen_first_frames'), name='first-frames')
app.mount('/artifacts', StaticFiles(directory=ARTIFACTS), name='artifacts')
app.mount('/', StaticFiles(directory=WEB/'frontend', html=True), name='frontend')
