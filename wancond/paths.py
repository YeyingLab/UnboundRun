"""Project-local paths for the Parkour dataset and Wan checkpoint."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
USER_ROOT = Path(os.environ.get('PARKOUR_USER_ROOT', PROJECT))
DEFAULT_CHECKPOINT = Path(os.environ.get('WAN_CHECKPOINT', PROJECT / 'models/Wan2.2-TI2V-5B'))


def check_checkpoint(path, components=('vae', 'text', 'dit')):
    import json
    path = Path(path).resolve()
    required = []
    if 'vae' in components:
        required.append(path / 'Wan2.2_VAE.pth')
    if 'text' in components:
        required.extend([path / 'models_t5_umt5-xxl-enc-bf16.pth', path / 'google/umt5-xxl/tokenizer_config.json'])
    if 'dit' in components:
        index = path / 'diffusion_pytorch_model.safetensors.index.json'
        required.append(index)
        if index.exists():
            required.extend(path / f for f in set(json.loads(index.read_text())['weight_map'].values()))
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing model files: ' + ', '.join(missing))
    return path
