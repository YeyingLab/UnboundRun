"""Check paired capture filenames, dimensions, semantic IDs and frame counts."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--output',type=Path)
    a=p.parse_args();result=json.loads((a.raw/'capture_result.json').read_text())
    count=int(result['frames']);sizes=set();unknown=set();classes={0,1,2,3,6,7,8,10}
    for i in range(count):
        stem=a.raw/'raw'/f'{i:06d}'
        with Image.open(str(stem)+'.jpg') as rgb,Image.open(str(stem)+'.whitebox.jpg') as wb,Image.open(str(stem)+'.ids.png') as ids:
            if rgb.size!=wb.size or rgb.size!=ids.size:raise ValueError(f'Unaligned dimensions at frame {i}')
            sizes.add(rgb.size);unknown.update(set(np.unique(np.asarray(ids)).tolist())-classes)
        meta=json.loads(Path(str(stem)+'.json').read_text())
        if int(meta.get('label_invalid_pixels',0)):raise ValueError(f'Invalid semantic pixels at frame {i}')
    if unknown:raise ValueError(f'Unknown semantic categories: {sorted(unknown)}')
    report={'frames':count,'sizes':sorted(sizes),'invalid_labels':0,'paired_files_valid':True,
        'scope':'File/dimension/label checks. Does not establish cross-engine geometric agreement.'}
    if a.output:a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
