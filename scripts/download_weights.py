"""Download and SHA-256 verify a selected Parkour stage from ModelScope."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = 'dddb0513/parkour-world-model'


def select_files(manifest, stage, variant):
    selected = []
    for entry in manifest['files']:
        path = Path(entry['path'])
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Invalid path in model manifest')
        if entry.get('role') in ('shared_vae', 'fixed_scene_prompt'):
            selected.append(entry)
            continue
        number = entry.get('stage')
        if number not in range(4) or stage not in ('all', str(number)):
            continue
        wanted = ('ema' if number == 2 else 'student') if variant == 'preferred' else variant
        if wanted == 'all' or entry.get('variant') == wanted:
            selected.append(entry)
    if not any('stage' in entry for entry in selected):
        raise ValueError('The requested stage/variant has no checkpoints')
    return selected


def verify(root, entries):
    for entry in entries:
        file = root / entry['path']
        if file.stat().st_size != entry['bytes']:
            raise ValueError('Size mismatch: ' + entry['path'])
        digest = hashlib.sha256()
        with file.open('rb') as stream:
            for block in iter(lambda: stream.read(16 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != entry['sha256']:
            raise ValueError('SHA-256 mismatch: ' + entry['path'])
        print('Verified ' + entry['path'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-id', default=REPO)
    parser.add_argument('--stage', choices=('0','1','2','3','all'), default='3')
    parser.add_argument('--variant', choices=('preferred','student','ema','all'), default='preferred',
                        help='preferred: Stage 2 EMA, other stages student')
    parser.add_argument('--out', type=Path, default=ROOT / 'models/parkour-release')
    parser.add_argument('--token-file', type=Path, help='Read token from a local file without printing it')
    args = parser.parse_args()
    from modelscope_hub import HubApi
    token = args.token_file.read_text().strip() if args.token_file else os.getenv('MODELSCOPE_API_TOKEN')
    api = HubApi(token=token)
    manifest_path = api.download_file(args.repo_id, 'model', 'manifest.json', force=True)
    manifest = json.loads(manifest_path.read_text())
    entries = select_files(manifest, args.stage, args.variant)
    metadata = ['README.md','LICENSE','configuration.json','manifest.json','SHA256SUMS',
                'stage*/completion.json','stage*/inference_config.json']
    api.download_repo(args.repo_id, 'model', local_dir=str(args.out),
                      allow_patterns=[entry['path'] for entry in entries] + metadata)
    verify(args.out, entries)
    print('Download and verification complete: ' + str(args.out.resolve()))
    checkpoint = 'stage3/dit_step500.safetensors' if any(e['path'] == 'stage3/dit_step500.safetensors' for e in entries) else None
    if checkpoint:
        print('PARKOUR_CHECKPOINT=' + str((args.out / checkpoint).resolve()))
        print('PARKOUR_VAE_PATH=' + str((args.out / 'shared/Wan2.2_VAE.pth').resolve()))
        print('PARKOUR_TEXT_PATH=' + str((args.out / 'shared/text_table.pt').resolve()))


if __name__ == '__main__':
    main()
