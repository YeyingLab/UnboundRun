"""Check installation without loading weights or creating CUDA contexts."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', action='store_true', help='Also require configured inference files')
    p.add_argument('--egl', action='store_true', help='Enumerate EGL devices without creating a context')
    args = p.parse_args()
    import os
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    packages = {}
    for name in ['torch', 'fastapi', 'uvicorn', 'websockets', 'numpy', 'Pillow', 'safetensors',
                 'einops', 'moderngl', 'glcontext', 'python-dotenv', 'httpx', 'python-multipart']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    commands = {name: shutil.which(name) is not None for name in ['ffmpeg', 'ffprobe']}
    result = {'python': sys.version.split()[0], 'packages': packages, 'commands': commands}
    ok = all(packages.values()) and all(commands.values()) and sys.version_info >= (3, 11)
    if args.models:
        defaults = {'PARKOUR_CHECKPOINT': 'stage3/dit_step500.safetensors',
                    'PARKOUR_VAE_PATH': 'shared/Wan2.2_VAE.pth', 'PARKOUR_TEXT_PATH': 'shared/text_table.pt'}
        found = {key: Path(os.getenv(key, str(ROOT / 'models/parkour-release' / rel))).is_file()
                 for key, rel in defaults.items()}
        result['model_files'] = found
        ok = ok and all(found.values())
    if args.egl:
        try:
            from unboundrun.egl import devices
            result['egl_devices'] = devices()
            ok = ok and bool(result['egl_devices'])
        except (OSError, RuntimeError) as exc:
            result['egl_error'] = str(exc)
            ok = False
    result['ok'] = ok
    print(json.dumps(result, indent=2))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
