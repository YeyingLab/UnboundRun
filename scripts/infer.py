"""Generate a video from whitebox observations, one style frame and optional geometry."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--whitebox',type=Path,required=True)
    parser.add_argument('--style',type=Path,required=True)
    parser.add_argument('--geometry',type=Path,help='NPZ with depth, normals, ids, cams for all input frames')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/unboundrun.mp4')
    parser.add_argument('--memory',choices=['fifo19','reference','fast','cached'],default='reference')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--vae',type=Path)
    parser.add_argument('--text',type=Path)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--profile',choices=['native','fast'],default='native')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--max-blocks',type=int)
    parser.add_argument('--check-inputs',action='store_true',help='Validate inputs without loading models or using CUDA')
    args=parser.parse_args(argv)
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    for value,name in [(args.checkpoint,'PARKOUR_CHECKPOINT'),(args.vae,'PARKOUR_VAE_PATH'),(args.text,'PARKOUR_TEXT_PATH')]:
        if value:os.environ[name]=str(value.resolve())
    if args.max_blocks is not None and args.max_blocks<1:parser.error('--max-blocks must be positive')
    for p in [args.whitebox,args.style]+([args.geometry] if args.geometry else []):
        if not p.is_file():parser.error(f'Input file does not exist: {p}')
    if args.memory!='fifo19' and not args.geometry:
        parser.error('Visibility memory requires --geometry. For image-only input select --memory fifo19.')
    if args.memory in ('fast','cached') and args.profile!='native':
        parser.error('Optimized memory currently requires --profile native')
    import numpy as np
    from PIL import Image
    from unboundrun.geometry import validate_geometry
    from unboundrun.video import video_info,frames,VideoWriter
    size=(832,480) if args.profile=='native' else (448,256)
    geometry=None
    if args.geometry:
        with np.load(args.geometry,allow_pickle=False) as source:
            geometry={k:source[k] for k in ['depth','ids','normals','cams']}
        validate_geometry(geometry,frames=len(geometry['depth']))
        if geometry['depth'].shape[1:]!=(size[1]//2,size[0]//2):
            parser.error('Geometry must be rendered at half the selected video resolution')
    info=video_info(args.whitebox)
    image=Image.open(args.style).convert('RGB')
    if args.check_inputs:
        count=sum(1 for _ in frames(args.whitebox,size))
        if geometry is not None and len(geometry['depth'])!=count:
            parser.error('Video and geometry frame counts differ')
        if count<5 or (count-1)%4:
            parser.error('The example requires 1+4K video frames (for example 81)')
        print(json.dumps({'input_frames':count,'blocks':(count-1)//4,'size':size,
                          'fps':info['fps'],'memory':args.memory,'geometry':geometry is not None},indent=2))
        return
    import torch
    if not torch.cuda.is_available():parser.error('CUDA is required for video generation; --check-inputs is CPU-only')
    from parkour_demo.backend.engine import GraphEngine
    from unboundrun.memory import prepare_session,attach_memory,push,close_session
    engine=GraphEngine(args.device)
    reader=frames(args.whitebox,size)
    try:
        first=next(reader)
        prepare_session(engine)
        pixels=engine.start(image,Image.fromarray(first),profile=args.profile,seed=args.seed)
        attach_memory(engine,args.memory)
        emitted,block=1,0
        with VideoWriter(args.output,size,info['fps']) as writer:
            writer.write(pixels)
            while args.max_blocks is None or block<args.max_blocks:
                current=[]
                for _ in range(4):
                    try:current.append(next(reader))
                    except StopIteration:break
                if not current:break
                if len(current)!=4:raise ValueError('Input must contain 1+4K frames; incomplete final block')
                g=None
                if geometry is not None:
                    g={key:value[emitted:emitted+4] for key,value in geometry.items()}
                out,_=push(engine,np.stack(current),g)
                writer.write(out)
                emitted+=4;block+=1
                print(f'Generated block {block}, {emitted} frames',flush=True)
        print(f'Saved {args.output}')
    finally:
        reader.close()
        close_session(engine)


if __name__=='__main__':main()
