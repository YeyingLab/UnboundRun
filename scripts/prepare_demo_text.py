"""Build the exact scene-prompt text cache required by the video deployment."""
import argparse
from pathlib import Path
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from dotenv import load_dotenv
load_dotenv(root / '.env')
from parkour_demo.backend.engine import SCENE_PROMPT, TEXT_PATH
from precompute_wan_magpie import encode_text
from wancond.paths import DEFAULT_CHECKPOINT, check_checkpoint

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
parser.add_argument('--out', type=Path, default=TEXT_PATH.parent)
parser.add_argument('--device', default='cuda:0')
args = parser.parse_args()
if TEXT_PATH.name != 'text_table.pt' and args.out == TEXT_PATH.parent:
    parser.error('Default output requires PARKOUR_TEXT_PATH to end in text_table.pt')
args.out.mkdir(parents=True, exist_ok=True)
checkpoint = check_checkpoint(args.checkpoint, ('text',))
encode_text([{'prompt':SCENE_PROMPT}], args.out, checkpoint, args.device)
print(args.out / 'text_table.pt')
