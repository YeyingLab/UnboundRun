"""Start the extracted application without depending on the original checkout."""
import argparse
import os
from pathlib import Path
import sys
from dotenv import load_dotenv

root = Path(__file__).resolve().parents[1]
load_dotenv(root / '.env')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--host', default='127.0.0.1')
parser.add_argument('--port', type=int, default=8005)
parser.add_argument('--whitebox-only', action='store_true')
parser.add_argument('--qwen', action='store_true')
parser.add_argument('--agent', action='store_true', help='Start the Qwen3-VL-8B map dialogue worker')
args = parser.parse_args()
if sum((args.whitebox_only, args.qwen, args.agent)) > 1:
    parser.error('Choose only one of --qwen, --agent and --whitebox-only')
if args.agent:
    os.environ['CUDA_VISIBLE_DEVICES'] = os.getenv('PARKOUR_AGENT_CUDA_VISIBLE_DEVICES', '0')
    module = 'parkour_demo.agent_backend.server:app'
    port = 17862 if args.port == 8005 else args.port
elif args.qwen:
    os.environ['CUDA_VISIBLE_DEVICES'] = os.getenv('QWEN_CUDA_VISIBLE_DEVICES', '0')
    module = 'web_demo.image_backend.server:app'
    port = 17861 if args.port == 8005 else args.port
else:
    module, port = 'parkour_demo.backend.server:app', args.port
    if args.whitebox_only:
        os.environ['PARKOUR_WHITEBOX_ONLY'] = '1'
command = [sys.executable, '-m', 'uvicorn', module, '--host', args.host, '--port', str(port)]
if not args.qwen and not args.agent:
    cert, key = os.getenv('PARKOUR_TLS_CERT'), os.getenv('PARKOUR_TLS_KEY')
    if bool(cert) != bool(key):
        parser.error('Configure both PARKOUR_TLS_CERT and PARKOUR_TLS_KEY')
    if cert:
        command += ['--ssl-certfile', cert, '--ssl-keyfile', key]
    command += ['--ws-max-size', '8388608']
os.chdir(root)
os.execv(sys.executable, command)
