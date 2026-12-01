"""Parkour stage plans, input contract and successful-stage/checkpoint checks."""
import gc
import json
import math
from pathlib import Path

from wancond.parkour_data import DATASET, REFERENCE_TYPE

CONDITIONING = ['whitebox_video', 'clip_first_rgb', 'prompt']


def choose_freest_gpus(free, count=4):
    if len(free) < count:
        raise ValueError(f'Need {count} GPUs, found {len(free)}')
    return sorted(free, key=lambda index: (-free[index], int(index)))[:count]


def check_training_cache(root):
    manifest = json.loads((Path(root) / 'cache_manifest.json').read_text())
    config = manifest['config']
    if (config.get('dataset') != DATASET or config.get('reference_type') != REFERENCE_TYPE
            or not config.get('first_frame_condition') or config['ref_size'] != config['size']
            or config.get('frames') != 81 or config.get('fps') != 16):
        raise ValueError('Parkour requires whitebox video + clip-first RGB style image + prompt')
    for entry in manifest['clips']:
        if entry.get('reference_type') != REFERENCE_TYPE:
            raise ValueError(f'Incompatible reference image: {entry["file"]}')
    return config


def build_plan(stage0_run, gpus, steps=(10000, 6000, 12000, 500), preflight=False):
    root = Path(stage0_run).resolve()
    if len(steps) != 4 or any(step < 1 for step in steps):
        raise ValueError('Require four positive stage lengths')
    if preflight:
        runs = [root / f'stage{stage}' for stage in range(4)]
    else:
        runs = [root] + [root.parent / f'parkour_stage{stage}' for stage in range(1, 4)]
    raw = lambda stage: str(runs[stage] / 'dits' / f'dit_step{steps[stage]}.safetensors')
    ema = lambda stage: str(runs[stage] / 'ema' / f'ema_step{steps[stage]}.safetensors')
    common = dict(batch_size=1, num_workers=0 if preflight else 4, seed=0)
    stages = []
    for stage in range(4):
        settings = dict(common, max_steps=steps[stage], log_every=1 if preflight else (10 if stage == 3 else 20))
        if stage < 2:
            settings.update(save_every=steps[stage] if preflight else 1000,
                            val_every=1 if preflight else 500, val_batches=1 if preflight else 32,
                            warmup=1 if preflight else 200, grad_accum=1, p_first=1.)
            if stage == 1:
                settings['init'] = raw(0)
        elif stage == 2:
            settings.update(init=raw(1), save_every=steps[stage] if preflight else 500,
                            student_save_every=steps[stage] if preflight else 1000, keep_ema=2,
                            val_every=1 if preflight else 500, val_batches=1 if preflight else 32,
                            warmup=1 if preflight else 100, grad_accum=1,
                            discrete_cd_N=48, guidance=1., lr=2e-6,
                            ema_decay=.99, ema_start=0 if preflight else 200)
        else:
            settings.update(student_ckpt=ema(2), teacher_ckpt=raw(0),
                            save_every=steps[stage] if preflight else 100,
                            student_save_every=steps[stage] if preflight else 100, keep_aux=2,
                            lr=2e-6, lr_critic=1e-6, warmup=1 if preflight else 100,
                            denoise_list='1000,250', num_gen_frames=20, grad_horizon=20,
                            critic_steps=5, kv_window=19, sink_size=1, rope_cap=20,
                            ema_decay=.99, ema_start=0 if preflight else 100)
        stages.append(dict(stage=stage, run=str(runs[stage]), settings=settings,
                           final_student=raw(stage), final_ema=ema(stage) if stage >= 2 else None))
    return dict(schema=1, dataset=DATASET, gpus=gpus, world_size=len(gpus.split(',')),
                conditioning=CONDITIONING, preflight=preflight, stages=stages)


def training_command(project, stage):
    command = ['bash', str(Path(project) / 'scripts/run_parkour.sh'), f'train{stage["stage"]}']
    for key, value in stage['settings'].items():
        command.extend([f'--{key}', str(value)])
    return command


def validate_checkpoint(path, causal):
    import torch
    import safetensors.torch as st
    from gamemaster.models.gamemaster_dit import GameMasterDiT, ti2v_5b_config
    from wancond.cond import attach_cond
    torch.set_num_threads(4)
    with torch.device('meta'):
        model = attach_cond(GameMasterDiT(**ti2v_5b_config(), causal=causal, zero_init_head=False))
    weights = st.load_file(str(path))
    model.load_state_dict(weights, strict=True, assign=True)
    condition = model.cond_embedding.weight
    if not torch.isfinite(condition).all() or condition.abs().max().item() == 0:
        raise RuntimeError(f'Invalid/untrained condition weights: {path}')
    del weights, model, condition
    gc.collect()


def validate_stage(stage, world_size, check_weights=True):
    root, number, expected = Path(stage['run']), stage['stage'], stage['settings']['max_steps']
    split = json.loads((root / 'split.json').read_text())
    if (split.get('stage') != number or split.get('dataset') != DATASET
            or split.get('world_size') != world_size or split.get('conditioning') != CONDITIONING):
        raise RuntimeError(f'Stage identity/conditioning/GPU count mismatch: {root}')
    records = [json.loads(line) for line in (root / 'metrics.jsonl').read_text().splitlines() if line.strip()]
    if ([r['step'] for r in records] != list(range(1, expected + 1))
            or f'STAGE{number}_DONE' not in (root / 'train.log').read_text()):
        raise RuntimeError(f'Incomplete Stage {number}: {root}')
    keys = ('train_loss', 'grad_norm') if number < 2 else (('cd_loss', 'grad_norm') if number == 2 else
             ('dmd_loss', 'critic_loss', 'dmd_grad_norm', 'student_grad_norm', 'critic_grad_norm'))
    if any(not math.isfinite(record[key]) for record in records for key in keys):
        raise RuntimeError(f'Nonfinite Stage {number} losses/gradients')
    if number < 3:
        validation_key = 'val_cd_loss' if number == 2 else 'val_loss'
        if validation_key not in records[-1] or any(not math.isfinite(r[validation_key]) for r in records if validation_key in r):
            raise RuntimeError(f'Missing or nonfinite Stage {number} validation')
        if not any(record['grad_norm'] > 0 for record in records):
            raise RuntimeError(f'Stage {number} received no gradient')
    elif not all(r['critic_grad_norm'] > 0 for r in records) or not any(r['student_grad_norm'] > 0 for r in records):
        raise RuntimeError('DMD requires nonzero critic and post-first-step student gradients')
    paths = [(Path(stage['final_student']), number != 0)]
    if number >= 2:
        paths.append((Path(stage['final_ema']), True))
    if number == 3:
        paths.append((root / 'critic' / f'critic_step{expected}.safetensors', False))
    for path, causal in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f'Missing final checkpoint: {path}')
        if check_weights:
            validate_checkpoint(path, causal)
    return dict(status='passed', stage=number, steps=expected, world_size=world_size,
                final_metrics=records[-1], checkpoints=[str(path) for path, _ in paths],
                strict_checkpoint_load=check_weights)
