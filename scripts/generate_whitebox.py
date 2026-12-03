"""Generate a whitebox clip and synchronized memory geometry without Unreal."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'third_party/parkour')]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'outputs/whitebox')
    p.add_argument('--episode',type=Path,help='Optional existing raw episode JSON')
    p.add_argument('--seed',type=int,default=1102)
    p.add_argument('--style',default='mediterranean')
    p.add_argument('--frames',type=int,default=81)
    p.add_argument('--fps',type=int,default=16,choices=[12,16,24,48])
    p.add_argument('--start-step',type=int,default=0)
    p.add_argument('--software-egl',action='store_true')
    p.add_argument('--style-frame',type=Path,help='Optional RGB style image; otherwise use the first whitebox frame')
    p.add_argument('--save-episode',action='store_true')
    a=p.parse_args(argv)
    if a.frames<5 or (a.frames-1)%4:p.error('--frames must be 1+4K and at least 5')
    if a.start_step<0:p.error('--start-step cannot be negative')
    if a.software_egl:os.environ['PARKOUR_EGL_SOFTWARE']='1'
    import numpy as np
    from PIL import Image,ImageOps
    from pk.episode import body_for_run,make_episode,to_json
    from pk.motion import rot_matrix
    from parkour_demo.backend.whitebox import WorldRenderer
    from unboundrun.video import VideoWriter
    if a.episode:e=json.loads(a.episode.read_text())
    else:
        body=body_for_run(a.seed)
        course,state=make_episode(a.seed,0,body,style=a.style)
        e=to_json(0,a.seed,body,course,state)
    stride=e['sim_hz']//a.fps
    last=a.start_step+(a.frames-1)*stride
    if last>=e['steps']:p.error('Requested frames exceed this episode; reduce --frames or --start-step')
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    if a.save_episode:(out/'episode.json').write_text(json.dumps(e,separators=(',',':'))+'\n')
    cams=np.asarray(e['cam']).reshape(-1,7)
    joints=np.asarray(e['joints']).reshape(e['steps'],-1,3)
    feet=np.asarray(e['feet']).reshape(-1,3)
    rots=np.asarray(e['rot']).reshape(-1,3)
    renderer=WorldRenderer(episode_provider=lambda *args:e)
    size=(832,480);buffers={k:[] for k in ['depth','ids','normals','cams']}
    with VideoWriter(out/'whitebox.mp4',size,a.fps) as video:
        for f in range(a.frames):
            step=a.start_step+f*stride
            world_body=feet[step]+joints[step]@rot_matrix(*rots[step])
            pose={'cam':cams[step].tolist(),'chunks':[{'seed':a.seed,'index':0,'style':a.style,
                'yaw':0,'offset':[0,0,0],'step':step,'body':world_body.reshape(-1).tolist()}]}
            image=renderer.render(pose,size)
            geometry=renderer.render(pose,(416,240),canvas_size=size,geometry_only=True)
            if f==0:
                style=Image.open(a.style_frame).convert('RGB') if a.style_frame else Image.fromarray(image)
                ImageOps.fit(style,size,method=Image.Resampling.LANCZOS).save(out/'style.png')
                Image.fromarray(image).save(out/'whitebox_first.png')
            video.write(image)
            for k in buffers:buffers[k].append(geometry[k])
            if f%20==0:print(f'Rendered {f+1}/{a.frames} frames',flush=True)
    np.savez_compressed(out/'geometry.npz',**{k:np.stack(v) for k,v in buffers.items()})
    (out/'example.json').write_text(json.dumps({'frames':a.frames,'fps':a.fps,
        'size':size,'geometry_size':[416,240],'simulation_hz':e['sim_hz'],
        'depth':'positive camera-forward centimeters','normals':'world-space unit vectors',
        'camera':'x,y,z,pitch,yaw,roll,horizontal_fov_deg after canvas crop',
        'seed':a.seed,'style':a.style,'start_step':a.start_step,
        'style_reference':'provided RGB image' if a.style_frame else 'first whitebox frame'},indent=2)+'\n')
    print(f'Saved {out}')


if __name__=='__main__':main()
