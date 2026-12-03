"""Small streaming FFmpeg adapters; no paper-evaluation dependencies."""
import json
from fractions import Fraction
from pathlib import Path
import subprocess
import numpy as np


def video_info(path):
    result=subprocess.run(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,avg_frame_rate,nb_frames','-of','json',str(path)],
        check=True,capture_output=True,text=True)
    streams=json.loads(result.stdout)['streams']
    if not streams:
        raise ValueError('Input has no video stream')
    result=streams[0]
    result['fps']=str(Fraction(result.get('avg_frame_rate','16/1')))
    return result


def frames(path,size):
    w,h=size
    proc=subprocess.Popen(['ffmpeg','-v','error','-i',str(path),'-vf',
        f'scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}',
        '-an','-threads','2','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        length=w*h*3
        while True:
            data=bytearray()
            while len(data)<length:
                piece=proc.stdout.read(length-len(data))
                if not piece:break
                data.extend(piece)
            if not data:break
            if len(data)!=length:raise ValueError('Incomplete decoded video frame')
            yield np.frombuffer(data,np.uint8).reshape(h,w,3).copy()
        error=proc.stderr.read().decode(errors='replace')
        if proc.wait(timeout=10):raise RuntimeError(error.strip() or 'FFmpeg decode failed')
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        proc.stderr.close()


class VideoWriter:
    def __init__(self,path,size,fps):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        w,h=size
        self.proc=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24',
            '-s',f'{w}x{h}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-crf','18',
            '-pix_fmt','yuv420p','-threads','2',str(path)],stdin=subprocess.PIPE,stderr=subprocess.PIPE)

    def write(self,images):
        arr=np.asarray(images,dtype=np.uint8)
        self.proc.stdin.write(np.ascontiguousarray(arr).tobytes())

    def close(self):
        if self.proc.stdin.closed:return
        self.proc.stdin.close()
        error=self.proc.stderr.read().decode(errors='replace')
        code=self.proc.wait(timeout=30)
        self.proc.stderr.close()
        if code:raise RuntimeError(error.strip() or 'FFmpeg encode failed')

    def __enter__(self):return self
    def __exit__(self,typ,value,tb):self.close()
