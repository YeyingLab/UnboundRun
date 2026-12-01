"""GPU encoding, four-stage 5B preflight, and automatic Parkour Stage 0 -> 1 -> 2 -> 3."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from precompute_wan_magpie import atomic_save
from wancond.parkour_training import build_plan, choose_freest_gpus, training_command, validate_stage
from wancond.paths import DEFAULT_CHECKPOINT, check_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    user_root = PROJECT.parent.parent
    parser.add_argument('--data-root', type=Path, default=Path(os.environ.get('PARKOUR_DATA', PROJECT / 'data/GameCrafter-Parkour-v3')))
    parser.add_argument('--gpus', required=True)
    parser.add_argument('--run', type=Path, default=PROJECT / 'runs/parkour_stage0')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--max-steps', type=int, default=10000)
    parser.add_argument('--stage1-steps', type=int, default=6000)
    parser.add_argument('--stage2-steps', type=int, default=12000)
    parser.add_argument('--stage3-steps', type=int, default=500)
    parser.add_argument('--save-every', type=int, default=1000)
    parser.add_argument('--port', type=int, default=29523)
    parser.add_argument('--auto-select-gpus', action='store_true',
                        help='Choose the four GPUs with the most free VRAM before each GPU stage')
    parser.add_argument('--resume-precompute', action='store_true',
                        help='Reuse completed encoding/preflight artifacts while upgrading an encoding-only pipeline')
    args = parser.parse_args()
    args.run = args.run.resolve()
    args.data_root = args.data_root.resolve()
    gpus = args.gpus.split(',')
    steps = (args.max_steps, args.stage1_steps, args.stage2_steps, args.stage3_steps)
    if (not all(g.isdigit() for g in gpus) or len(set(gpus)) != len(gpus)
            or min(*steps, args.save_every) < 1 or args.stage3_steps < 2):
        parser.error('Require distinct GPU indices, positive step/save intervals and at least two DMD steps')
    if args.auto_select_gpus and len(gpus) != 4:
        parser.error('--auto-select-gpus requires a four-GPU initial selection')
    args.run.mkdir(parents=True, exist_ok=True)
    lock = (args.run / '.pipeline.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = None
    if args.resume_precompute:
        previous = json.loads((args.run / 'pipeline_state.json').read_text())
        if not previous.get('preflight_checkpoint_strict_load') or not previous.get('preflight_control_updated'):
            raise RuntimeError('Encoding upgrade requires a completed original 5B preflight')
    check_checkpoint(args.checkpoint)
    cache = args.data_root / 'wancond_parkour_cache'
    smoke_cache = args.data_root / 'wancond_parkour_smoke/cache'
    plan = build_plan(args.run, args.gpus, steps)
    plan['gpu_policy'] = 'four_highest_free_before_each_stage' if args.auto_select_gpus else 'fixed'
    plan['stages'][0]['settings']['save_every'] = args.save_every
    preflight = build_plan(args.run / 'preflight_four_gpu', args.gpus, (1, 1, 1, 2), preflight=True)
    plan_file = args.run / 'training_plan.json'
    if plan_file.exists():
        old_plan = json.loads(plan_file.read_text())
        # Device placement may change while checkpoint handoffs and training settings stay fixed.
        fixed_settings = lambda value: {k:v for k,v in value.items() if k not in ('gpus', 'gpu_policy')}
        if fixed_settings(old_plan) != fixed_settings(plan):
            raise RuntimeError('Training plan changed; use a fresh run directory')
    atomic_save(plan, plan_file)
    atomic_save(preflight, args.run / 'preflight_plan.json')
    state = dict(pid=os.getpid(), status='running', stage='starting', gpus=args.gpus, world_size=len(gpus),
                 cache=str(cache), smoke_cache=str(smoke_cache), run=str(args.run),
                 max_steps=args.max_steps, save_every=args.save_every,
                 stage_steps=list(steps), stage_runs=[s['run'] for s in plan['stages']],
                 conditioning=plan['conditioning'], training_plan=str(plan_file),
                 gpu_policy=plan['gpu_policy'], initial_gpus=args.gpus,
                 started_at=datetime.now(timezone.utc).isoformat())
    if previous:
        state.update(resumed_from=previous.get('stage'), previous_pid=previous['pid'],
                     reused_original_preflight=True, preflight_checkpoint_strict_load=True,
                     preflight_control_updated=True)
    active = None

    def update(**fields):
        state.update(fields, updated_at=datetime.now(timezone.utc).isoformat())
        atomic_save(state, args.run / 'pipeline_state.json')
        print(json.dumps(state, ensure_ascii=False), flush=True)

    environment = dict(os.environ, WAN_PYTHON=sys.executable, WAN_CHECKPOINT=str(args.checkpoint),
                       PARKOUR_DATA=str(args.data_root), PARKOUR_CACHE=str(cache),
                       PARKOUR_RUN=str(args.run), PARKOUR_GPUS=args.gpus, PARKOUR_PORT=str(args.port),
                       OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
                       PYTHONUNBUFFERED='1')
    launcher = ['bash', str(PROJECT / 'scripts/run_parkour.sh')]

    def execute(stage, command, extra_env=None):
        nonlocal active
        path = args.run / f'{stage}.log'
        update(stage=stage, status='running', command=command, stage_log=str(path), child_pid=None)
        with path.open('a') as log:
            active = subprocess.Popen(command, cwd=PROJECT, env=dict(environment, **(extra_env or {})),
                                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            update(child_pid=active.pid)
            code = active.wait()
        active = None
        if code:
            raise RuntimeError(f'{stage} exited {code}; see {path}')
        update(last_completed_stage=stage, child_pid=None)

    def stop(signum, frame):
        if active is not None and active.poll() is None:
            os.killpg(active.pid, signal.SIGTERM)
        raise RuntimeError(f'Pipeline interrupted by signal {signum}')

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def wait_memory(required_gib, next_stage):
        while True:
            result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, check=True)
            free = {i.strip(): int(m.strip()) for i, m in (line.split(',') for line in result.stdout.splitlines())}
            if args.auto_select_gpus:
                selected = choose_freest_gpus(free, 4)
                if selected != gpus:
                    gpus[:] = selected
                    environment['PARKOUR_GPUS'] = ','.join(gpus)
                    update(gpus=environment['PARKOUR_GPUS'], gpu_selected_for=next_stage, free_memory_mib=free)
                atomic_save(dict(gpus=','.join(gpus), selected_for=next_stage, free_memory_mib=free,
                                 criterion=plan['gpu_policy'], updated_at=datetime.now(timezone.utc).isoformat()),
                            args.run / 'gpu_selection.json')
            if all(free[gpu] >= required_gib * 1024 for gpu in gpus):
                return
            update(stage='waiting_gpus', next_stage=next_stage, free_memory_mib=free,
                   required_mib=required_gib * 1024)
            time.sleep(20)

    def run_stages(stage_plan, data, prefix):
        for stage in stage_plan['stages']:
            number, output = stage['stage'], Path(stage['run'])
            if (output / 'split.json').exists() or (output / 'metrics.jsonl').exists():
                # Complete prior runs are reusable; partial training never silently resets its optimizer.
                summary = validate_stage(stage, len(gpus))
            else:
                required = 90 if number == 3 else (70 if number == 2 else 60)
                if len(gpus) == 1:
                    required = max(required, 110)
                wait_memory(required, f'{prefix}_stage{number}')
                execute(f'{prefix}_stage{number}', training_command(PROJECT, stage),
                        dict(PARKOUR_CACHE=str(data), PARKOUR_RUN=str(output)))
                update(stage=f'checking_{prefix}_stage{number}')
                summary = validate_stage(stage, len(gpus))
            atomic_save(summary, output / 'completion.json')
            update(**{f'{prefix}_stage{number}_passed': True})

    try:
        checkpoints = (math.ceil(args.max_steps / args.save_every) + math.ceil(args.stage1_steps / 1000)
                       + math.ceil(args.stage2_steps / 1000) + math.ceil(args.stage3_steps / 100) + 14)
        budget = checkpoints * 10 * 2**30 + 65 * 2**30
        if shutil.disk_usage(args.data_root).free < budget:
            raise RuntimeError(f'Insufficient disk space: need {budget / 2**30:.0f} GiB')
        execute('prepare', launcher + ['prepare'])
        wait_memory(30, 'text')
        execute('text', launcher + ['text'])
        smoke_cache.mkdir(parents=True, exist_ok=True)
        for name in ('text_table.pt', 'neg_emb.pt'):
            shutil.copy2(cache / name, smoke_cache / name)
        execute('precompute_smoke', launcher + ['precompute', '--limit-train', '2', '--limit-val', '2'],
                dict(PARKOUR_CACHE=str(smoke_cache)))
        execute('verify_smoke', launcher + ['verify', '--allow-subset'], dict(PARKOUR_CACHE=str(smoke_cache)))
        run_stages(preflight, smoke_cache, 'preflight')
        update(all_four_stage_preflights_passed=True)
        wait_memory(20, 'precompute')
        execute('precompute', launcher + ['precompute'])
        execute('verify', launcher + ['verify'])
        run_stages(plan, cache, 'train')
        update(status='complete', stage='done', finished_at=datetime.now(timezone.utc).isoformat())
    except BaseException as error:
        if active is not None and active.poll() is None:
            os.killpg(active.pid, signal.SIGTERM)
            active.wait()
        update(status='failed', error=str(error), child_pid=None)
        raise


if __name__ == '__main__':
    main()
