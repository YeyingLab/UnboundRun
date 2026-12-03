"""Index a finished capture and pack paired frames into training TAR shards."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True,help='Dataset data/<scene>/<run> directory')
    p.add_argument('--episodes',type=Path,help='Override the episode location recorded by the Windows capture')
    p.add_argument('--shard-size',type=int,default=1600)
    a=p.parse_args()
    if a.shard_size!=1600:p.error('Current training loader requires 1600-frame shards')
    if a.output.exists() and any(a.output.iterdir()):p.error('Output directory must be empty')
    a.output.mkdir(parents=True,exist_ok=True)
    script=Path(__file__).resolve().parent/'post/export_pk.py'
    env=os.environ.copy()
    if a.episodes:env['UNBOUNDRUN_EPISODES']=str(a.episodes.resolve())
    subprocess.run([sys.executable,str(script),str(a.raw.resolve()),str((a.output/'index').resolve())],check=True,env=env)
    result=json.loads((a.raw/'capture_result.json').read_text())
    count=int(result['frames'])
    for start in range(0,count,a.shard_size):
        final=a.output/f'frames-{start:06d}.tar';temp=final.with_suffix('.tar.tmp')
        with tarfile.open(temp,'w') as archive:
            for i in range(start,min(count,start+a.shard_size)):
                for suffix in ['.jpg','.whitebox.jpg','.ids.png','.json']:
                    f=a.raw/'raw'/f'{i:06d}{suffix}'
                    if not f.is_file():raise FileNotFoundError(f)
                    archive.add(f,arcname=f.name,recursive=False)
        temp.replace(final)
        print(final,flush=True)


if __name__=='__main__':main()
