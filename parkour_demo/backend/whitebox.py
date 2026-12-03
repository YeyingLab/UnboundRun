"""Render live poses in a private EGL process using the native training renderer."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import asyncio
import math
import os
import sys
import threading
import time

import numpy as np
from .courses import native_episode, ensure_episode, STYLES

# Install moderngl/glcontext using requirements.txt. The training pk renderer is bundled.
import moderngl
from unboundrun.egl import create_context
from pk.render import WhiteboxRenderer, VS, FS, prim_instances, capsule_instances, view_proj
from pk.dynamics import dyn_prims_at
from pk.rig import CAPSULES, JI

executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='parkour-egl')
_renderer=None
_worker=None
_worker_lock=threading.Lock()
_worker_closed=False


def render_status():
    if _worker is not None:
        return _worker.status()
    software=os.getenv('PARKOUR_EGL_SOFTWARE','0')=='1'
    return dict(software=software,
                gpu=None if software else int(os.getenv('PARKOUR_RENDER_GPU','0')), process_id=None,
                renderer=None, fallback_reason=None)


def _remote_render(poses,size,with_geometry,episodes):
    global _worker
    from unboundrun.render_worker import RenderWorker,RenderWorkerError
    with _worker_lock:
        if _worker_closed:
            raise RenderWorkerError('EGL worker is closed')
        if _worker is None:
            _worker=RenderWorker(software=os.getenv('PARKOUR_EGL_SOFTWARE','0')=='1',
                gpu=int(os.getenv('PARKOUR_RENDER_GPU','0')),
                timeout=float(os.getenv('PARKOUR_EGL_TIMEOUT','30')),
                fallback=os.getenv('PARKOUR_EGL_FALLBACK','1')=='1')
        worker=_worker
    return worker.render(poses,size,with_geometry,episodes)


def close_render_worker():
    global _worker,_worker_closed
    with _worker_lock:
        _worker_closed=True
        worker=_worker
        _worker=None
    if worker is not None:
        worker.close()
    executor.shutdown(wait=False,cancel_futures=True)


async def render_frames(poses,size,with_geometry=False):
    if not isinstance(poses,list) or not 1<=len(poses)<=4:
        raise ValueError('需要 1–4 个连续玩家姿态')
    keys={(int(c['seed']),int(c['index']),c['style'],c.get('plan_id',''))for pose in poses for c in pose['chunks']}
    episodes={key:await ensure_episode(*key) for key in keys}
    return await asyncio.get_running_loop().run_in_executor(executor,partial(_remote_render,poses,size,with_geometry,episodes))


def _render(poses,size,with_geometry=False):
    global _renderer
    if _renderer is None:_renderer=WorldRenderer()
    start=time.perf_counter()
    frames=[];geometry=[]
    for pose in poses:
        frames.append(_renderer.render(pose,size))
        if with_geometry:
            geometry.append(_renderer.render(pose,(size[0]//2,size[1]//2),canvas_size=size,geometry_only=True))
    frames=np.stack(frames)
    elapsed=(time.perf_counter()-start)*1000
    if with_geometry:
        buffers={key:np.stack([g[key] for g in geometry]) for key in ('depth','ids','normals','cams')}
        return frames,buffers,elapsed
    return frames,elapsed


def vector(value,n):
    a=np.asarray(value,dtype='f8')
    if a.shape!=(n,) or not np.isfinite(a).all() or np.abs(a).max()>1e9:
        raise ValueError('玩家姿态无效')
    return a


def static_instances(prims):
    """The exact native orthogonal transforms, vectorized over an entire city.

    For A=R*diag(size), inverse(A).T is R/size. Avoid tens of thousands
    of Python rot_matrix calls on a live renderer thread at course joins.
    """
    p=np.asarray(prims,dtype='f8');pitch,yaw,roll=np.deg2rad(p[:,7:10]).T
    sp,cp=np.sin(pitch),np.cos(pitch);sy,cy=np.sin(yaw),np.cos(yaw);sr,cr=np.sin(roll),np.cos(roll)
    axes=[np.stack([cp*cy,cp*sy,sp],1),
          np.stack([sr*sp*cy-cr*sy,sr*sp*sy+cr*cy,-sr*cp],1),
          np.stack([-(cr*sp*cy+sr*sy),cy*sr-cr*sp*sy,cr*cp],1)]
    out=np.empty((len(p),23),dtype='f4')
    for i,axis in enumerate(axes):
        out[:,i*3:i*3+3]=axis*p[:,4+i,None]
        out[:,12+i*3:15+i*3]=axis/p[:,4+i,None]
    out[:,9:12]=p[:,1:4];out[:,21]=.85;out[:,22]=p[:,10]
    return {shape:out[p[:,0]==shape].copy()for shape in range(3)if np.any(p[:,0]==shape)}


class WorldRenderer:
    def __init__(self,episode_provider=None):
        self.ctx=create_context()
        self.size=None;self.renderer=None;self.scenes=OrderedDict()
        self.episode_provider=episode_provider or native_episode
        self.geometry_targets=None

    def release_geometry(self):
        if self.geometry_targets is not None:
            for obj in self.geometry_targets['objects']:obj.release()
            self.geometry_targets=None

    def _release_renderer(self):
        if self.renderer is None:return
        r=self.renderer
        objects=[r.qvao,r.fbo,r.out_fbo,r.fbo.depth_attachment,
                 *r.out_fbo.color_attachments,r.col_tex,r.geo_tex,r.qprog,r.prog,*r.meshes.values()]
        seen=set()
        for obj in objects:
            if obj is not None and id(obj) not in seen:
                seen.add(id(obj));obj.release()
        self.renderer=None

    def close(self):
        self.clear()
        self.release_geometry()
        self._release_renderer()
        self.ctx.release()

    def geometry_target(self,size):
        if self.geometry_targets is None or self.geometry_targets['size']!=tuple(size):
            self.release_geometry()
            color=self.ctx.texture(size,4)
            normal_depth=self.ctx.texture(size,4,dtype='f4')
            ids=self.ctx.texture(size,1,dtype='f4')
            depth=self.ctx.depth_renderbuffer(size)
            fbo=self.ctx.framebuffer([color,normal_depth,ids],depth)
            self.geometry_targets=dict(size=tuple(size),fbo=fbo,normal_depth=normal_depth,ids=ids,
                objects=[fbo,color,normal_depth,ids,depth])
        return self.geometry_targets

    def configure(self,size):
        if self.size==tuple(size):return
        self.clear()
        self.release_geometry()
        self._release_renderer()
        r=WhiteboxRenderer(*size,ctx=self.ctx)
        # The original shader, extended solely with the same course-join clipping
        # planes used in the browser renderer. All shading/depth rules stay native.
        r.prog.release()
        vs=VS.replace('out vec3 v_n;', 'out vec3 v_world; out vec3 v_n;').replace('v_n = normalize', 'v_world = w; v_n = normalize')
        fs=FS.replace('in vec3 v_n;', 'in vec3 v_world; uniform vec4 u_clip,u_clip2; in vec3 v_n;').replace('void main(){','void main(){ if(dot(v_world,u_clip.xyz)+u_clip.w>0.0 || dot(v_world,u_clip2.xyz)+u_clip2.w>0.0) discard;')
        # The extra attachment is only bound for geometry passes. It leaves the
        # native whitebox color/normal/depth outputs and postprocessing unchanged.
        fs=fs.replace('void main(){','layout(location=2) out float f_semantic;\nvoid main(){ f_semantic=v_ac.y;')
        r.prog=self.ctx.program(vertex_shader=vs,fragment_shader=fs)
        self.renderer=r;self.size=tuple(size)

    def clear(self):
        for item in self.scenes.values():
            for vao,buf,_ in item['scene'].values():vao.release();buf.release()
        self.scenes.clear()

    def scene(self,chunk):
        seed=int(chunk['seed']);index=int(chunk['index']);style=chunk['style']
        plan_id=chunk.get('plan_id','')
        if not 0<=seed<=4294967295 or not 0<=index<=1000000 or style not in STYLES:raise ValueError('关卡标识无效')
        yaw=float(vector([chunk['yaw']],1)[0]);offset=vector(chunk['offset'],3)
        key=(seed,index,style,plan_id,yaw,*offset)
        if key in self.scenes:
            self.scenes.move_to_end(key);return self.scenes[key]
        episode=self.episode_provider(seed,index,style,plan_id)
        p=np.asarray(episode['prims'],dtype='f8').copy();a=math.radians(yaw);c,s=math.cos(a),math.sin(a)
        matrix=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        p[:,1:4]=p[:,1:4]@matrix.T+offset;p[:,8]+=yaw
        dyn_indices={e['i']for e in episode['dyn']}
        keep=np.ones(len(p),dtype=bool);keep[list(dyn_indices)]=False
        scene={shape:self.renderer._vao(shape,inst)for shape,inst in static_instances(p[keep]).items()}
        original={i:(v[0],v[1:4],v[4:7],v[7:10],v[10],v[11])for i in dyn_indices for v in [episode['prims'][i]]}
        item=dict(episode=episode,matrix=matrix,offset=offset,scene=scene,native_prims=original)
        self.scenes[key]=item
        while len(self.scenes)>4:
            _,old=self.scenes.popitem(last=False)
            for vao,buf,_ in old['scene'].values():vao.release();buf.release()
        return item

    def render(self,pose,size,*,canvas_size=None,geometry_only=False):
        self.configure(canvas_size or size);r=self.renderer;ctx=self.ctx
        cam=vector(pose['cam'],7).copy()
        if not 30<=cam[6]<=140:raise ValueError('相机视野角无效')
        # Source capture is 1280x704, then centre-cropped to the model rectangle.
        cam[6]=math.degrees(2*math.atan(math.tan(math.radians(cam[6])/2)*min(1,(size[0]/size[1])/(1280/704))))
        chunks=pose['chunks']
        if not isinstance(chunks,list) or not 1<=len(chunks)<=3:raise ValueError('关卡数量无效')
        target=self.geometry_target(size)['fbo'] if geometry_only else r.fbo
        target.use();ctx.viewport=(0,0,*size);ctx.enable(moderngl.DEPTH_TEST);ctx.disable(moderngl.CULL_FACE);target.clear(0,0,0,0,depth=1)
        vp,eye=view_proj(cam,*size);r.prog['u_vp'].write(vp.T.astype('f4').tobytes());r.prog['u_eye'].value=tuple(eye);r.prog['u_logfar'].value=math.log2(1+2e6);r.prog['u_mode'].value=0
        for chunk in chunks:
            item=self.scene(chunk);e=item['episode'];step=float(chunk['step'])
            if not math.isfinite(step) or not 0<=step<=e['steps']:raise ValueError('动作时间无效')
            r.prog['u_clip'].value=tuple(vector(chunk.get('clip',[0,0,0,0]),4));r.prog['u_clip2'].value=tuple(vector(chunk.get('clip2',[0,0,0,0]),4))
            for vao,_,n in item['scene'].values():vao.render(instances=n)
            # Dynamic keys are in course coordinates; transform AFTER evaluation.
            original=item['native_prims']
            dynamic=dyn_prims_at(original,e['dyn'],step)
            if chunk.get('manual'):
                dynamic=[p for p in dynamic if p[4]!=7]
                collected=set(chunk.get('collected',[]))
                for entry in e['dyn']:
                    p=original[entry['i']]
                    if p[4]==7 and entry['i'] not in collected:dynamic.append((p[0],p[1],p[2],(p[3][0],p[3][1]+entry.get('spin',0)*step,p[3][2]),p[4],p[5]))
            transformed=[(p[0],np.asarray(p[1])@item['matrix'].T+item['offset'],p[2],(p[3][0],p[3][1]+chunk['yaw'],p[3][2]),p[4],p[5])for p in dynamic]
            instances=prim_instances(transformed)
            if 'body' in chunk:
                body=vector(chunk['body'],66).reshape(22,3)@item['matrix'].T+item['offset']
                caps=[(body[JI[a]],body[JI[b]],rad*e['body']['scale'])for a,b,rad in CAPSULES]
                for shape,inst in capsule_instances(caps).items():instances[shape]=np.concatenate([instances[shape],inst])if shape in instances else inst
            for shape,inst in instances.items():
                vao,buf,n=r._vao(shape,inst);vao.render(instances=n);vao.release();buf.release()
        if geometry_only:
            buffers=self.geometry_targets
            geo=np.frombuffer(buffers['normal_depth'].read(),dtype=np.float32).reshape(size[1],size[0],4)[::-1].copy()
            ids=np.frombuffer(buffers['ids'].read(),dtype=np.float32).reshape(size[1],size[0])[::-1]
            return dict(depth=geo[...,3].copy(),normals=geo[...,:3].copy(),
                        ids=ids.round().astype(np.uint8),cams=cam)
        r.out_fbo.use();ctx.viewport=(0,0,*size);ctx.disable(moderngl.DEPTH_TEST);r.col_tex.use(0);r.geo_tex.use(1);r.qprog['u_col'].value=0;r.qprog['u_geo'].value=1;r.qprog['u_px'].value=(1/size[0],1/size[1]);r.qprog['u_strength'].value=.55;r.qvao.render(mode=moderngl.TRIANGLES,vertices=3)
        return np.frombuffer(r.out_fbo.read(components=3),np.uint8).reshape(size[1],size[0],3)[::-1].copy()
