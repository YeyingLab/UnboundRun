"""Audit and package the source checkout without weights, secrets or local outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = {'.git', '__pycache__', '.pytest_cache', 'node_modules', 'artifacts',
                 'build', 'dist', 'runtime', 'Binaries', 'Intermediate', 'Saved', 'DerivedDataCache'}
LOCAL_ROOTS = {'models', 'data', 'runs', 'outputs'}
RELEASE_DIR = Path('release')
FILE_MANIFEST = RELEASE_DIR / 'file-manifest.json'
CHECKSUMS = RELEASE_DIR / 'SHA256SUMS'
GENERATED = {FILE_MANIFEST, CHECKSUMS}


def selected_files():
    for path in sorted(ROOT.rglob('*')):
        rel = path.relative_to(ROOT)
        if any(p in EXCLUDED_DIRS or p.startswith('.venv') or p.endswith('.egg-info') for p in rel.parts):
            continue
        if rel.parts[0] in LOCAL_ROOTS or rel in GENERATED:
            continue
        if not path.is_file():
            continue
        if path.name.startswith('.env') and path.name != '.env.example':
            continue
        if path.suffix in ('.pyc', '.pyo', '.log', '.zip'):
            continue
        if path.is_symlink():
            raise ValueError(f'Symlinks must be resolved explicitly: {rel}')
        if path.suffix in ('.pem', '.key', '.p12', '.safetensors', '.pth', '.pt', '.ckpt'):
            raise ValueError(f'Unexpected credential or weight file: {rel}')
        if path.stat().st_size > 25 * 1024**2:
            raise ValueError(f'File exceeds GitHub web-upload limit: {rel}')
        yield path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT.parent/'UnboundRun-github.zip')
    p.add_argument('--manifest-only', action='store_true',
                   help='Audit and refresh checkout checksums without creating an archive')
    args = p.parse_args()
    if not args.manifest_only and args.out.resolve().is_relative_to(ROOT):
        p.error('Place the source archive outside the checkout')
    if not (ROOT / RELEASE_DIR / 'validation.json').is_file():
        p.error('Missing release/validation.json')
    files = list(selected_files())
    paths = {str(f.relative_to(ROOT)) for f in files}
    provenance = ROOT / RELEASE_DIR / 'source-manifest.json'
    source = json.loads(provenance.read_text())
    source['files'] = [f for f in source['files'] if f['path'] in paths]
    provenance.write_text(json.dumps(source, indent=2)+'\n')
    findings = []
    private_paths = re.compile(r'(?<![A-Za-z0-9_./-])/(?:data|home)/[A-Za-z0-9_.-]+/')
    secrets = re.compile(r'(?:sk-[A-Za-z0-9]{24,}|hf_[A-Za-z0-9]{24,}|gh[pousr]_[A-Za-z0-9]{24,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)')
    for f in files:
        if f.suffix in ('.py', '.js', '.md', '.json', '.toml', '.yml', '.yaml', '.txt', '.example', '.sh', '.ps1'):
            text = f.read_text(errors='replace')
            if private_paths.search(text) or secrets.search(text):
                findings.append(str(f.relative_to(ROOT)))
    if findings:
        raise ValueError(f'Private paths or credential patterns found in: {findings}')
    entries = [dict(path=str(f.relative_to(ROOT)), bytes=f.stat().st_size, sha256=digest(f)) for f in files]
    manifest = ROOT / FILE_MANIFEST
    manifest.write_text(json.dumps({'description':'Source payload. Generated checksums and this manifest are excluded to avoid self-reference.',
                                   'files':entries}, indent=2)+'\n')
    (ROOT / CHECKSUMS).write_text(''.join(f"{e['sha256']}  {e['path']}\n" for e in entries)
                                 + f'{digest(manifest)}  {FILE_MANIFEST.as_posix()}\n')
    if args.manifest_only:
        print(json.dumps({'files':len(entries), 'manifest':str(manifest), 'audit':'passed'}, indent=2))
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    archive_files = files + [manifest, ROOT / CHECKSUMS]
    with zipfile.ZipFile(args.out, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in archive_files:
            z.write(f, arcname='UnboundRun/'+str(f.relative_to(ROOT)))
    with zipfile.ZipFile(args.out) as z:
        if z.testzip() is not None:
            raise ValueError('Archive CRC verification failed')
    checksum = digest(args.out)
    args.out.with_suffix(args.out.suffix+'.sha256').write_text(f'{checksum}  {args.out.name}\n')
    print(json.dumps({'archive':str(args.out), 'files':len(archive_files),
                      'bytes':args.out.stat().st_size, 'sha256':checksum}, indent=2))


if __name__ == '__main__':
    main()
