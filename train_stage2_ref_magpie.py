"""Stage 2 consistency distillation with Magpie video conditions and global references."""
import argparse
import gc
import json
from pathlib import Path
import time

import safetensors.torch as st
import torch

from gamemaster.flow_match import FlowMatchScheduler
from gamemaster.models.gamemaster_dit import GameMasterDiT, ti2v_5b_config, tiny_config
from precompute_wan_magpie import atomic_save
from stage2_cd.cd_gm import cd_axis, cd_generator_loss, ema_update
from wancond.cond import attach_cond
from wancond.magpie_data import WanCondData, cache_splits, collate


def loss_for_batch(student, ema, teacher, batch, negative, sigmas, timesteps, index, guidance):
    ref = dict(lat=batch['ref_lat'], slots=batch['ref_slots'], cover=batch['cover'])
    return cd_generator_loss(student, ema, teacher, batch['latent'], batch['context'],
                             negative.expand(batch['latent'].shape[0], -1, -1), sigmas, timesteps,
                             index, guidance, teacher_forcing=True, cond=batch['cond'], ref=ref)[0]


def load_model(config, path, master=True):
    with torch.device('meta'):
        model = attach_cond(GameMasterDiT(**config, causal=True, zero_init_head=False,
                                          train_local_attn_size=20, train_sink_size=1))
    model.load_state_dict(st.load_file(str(path)), strict=True, assign=True)
    model.rope = type(model.rope)(model.dim // model.num_heads, max_pos=1024)
    model = model.float() if master else model.to(dtype=torch.bfloat16)
    attach_cond(model)
    return model


def main(dataset=None):
    is_parkour = dataset == 'parkour_v3'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--init', type=Path, required=True)
    parser.add_argument('--max_steps', type=int, default=12000)
    parser.add_argument('--discrete_cd_N', type=int, default=48)
    parser.add_argument('--guidance', type=float, default=1)
    parser.add_argument('--lr', type=float, default=2e-6)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--ema_decay', type=float, default=.99)
    parser.add_argument('--ema_start', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--grad_accum', type=int, default=1)
    parser.add_argument('--save_every', type=int, default=500, help='EMA save interval; 0 disables EMA saves')
    parser.add_argument('--student_save_every', type=int, default=1000,
                        help='Save and retain all raw student checkpoints at this interval and the final step; 0 disables')
    parser.add_argument('--keep_ema', type=int, default=2)
    parser.add_argument('--val_every', type=int, default=500)
    parser.add_argument('--val_batches', type=int, default=32)
    parser.add_argument('--log_every', type=int, default=20)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dry_run', action='store_true', help='tiny models with real Magpie caches')
    args = parser.parse_args()
    if (min(args.max_steps, args.batch_size, args.grad_accum, args.val_every, args.log_every, args.keep_ema) < 1
            or args.discrete_cd_N < 2 or min(args.save_every, args.student_save_every, args.warmup, args.ema_start, args.val_batches) < 0
            or not 0 <= args.ema_decay < 1):
        parser.error('Invalid training arguments')
    if is_parkour:
        from wancond.parkour_training import check_training_cache
        check_training_cache(args.data)
        if (args.out / 'split.json').exists() or (args.out / 'metrics.jsonl').exists():
            parser.error('Training output exists; choose a fresh directory')
    train, val = cache_splits(args.data)
    dataset, validation = WanCondData(args.data, train), WanCondData(args.data, val)
    dataset[0]
    validation[0]
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    accelerator = Accelerator(gradient_accumulation_steps=args.grad_accum, mixed_precision='bf16',
                              step_scheduler_with_optimizer=False)
    set_seed(args.seed, device_specific=True)
    args.out.mkdir(exist_ok=True, parents=True)
    if (args.out / 'metrics.jsonl').exists():
        raise RuntimeError('Output already contains training metrics; choose a fresh directory')

    def log(message):
        if accelerator.is_main_process:
            print(message, flush=True)
            with (args.out / 'train.log').open('a') as file:
                file.write(message + '\n')

    config = tiny_config() if args.dry_run else ti2v_5b_config()
    student = load_model(config, args.init)
    ema = load_model(config, args.init).requires_grad_(False).eval()
    teacher = load_model(config, args.init, master=False).requires_grad_(False).eval()
    student.use_gradient_checkpointing = True
    log(f'Initialized student/EMA/teacher strictly from {args.init}; student/EMA masters FP32')
    if accelerator.is_main_process:
        split_info = dict(train=train, val=val, args={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                          stage=2, world_size=accelerator.num_processes)
        if is_parkour:
            split_info.update(dataset='parkour_v3', conditioning=['whitebox_video', 'clip_first_rgb', 'prompt'])
        atomic_save(split_info, args.out / 'split.json')
    log(f'Stage 2 CD; train {len(train)}, val {len(val)}; world {accelerator.num_processes}; N={args.discrete_cd_N}')
    dl = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                                     collate_fn=collate, pin_memory=True)
    vl = torch.utils.data.DataLoader(validation, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                                     collate_fn=collate, pin_memory=True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0, betas=(0.0, .999))
    lr_schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, (step + 1) / max(1, args.warmup)))
    student, ema, teacher, optimizer, dl, vl, lr_schedule = accelerator.prepare(student, ema, teacher, optimizer, dl, vl, lr_schedule)
    if [p.shape for p in student.parameters()] != [p.shape for p in ema.parameters()]:
        raise RuntimeError('Student and EMA FSDP shards do not match')
    sigmas, timesteps = cd_axis(FlowMatchScheduler(shift=5), args.discrete_cd_N, accelerator.device)
    negative = torch.load(Path(args.data) / 'text_table.pt', map_location='cpu', weights_only=True)['emb'][''][None].to(accelerator.device, torch.bfloat16)
    index_rng = torch.Generator().manual_seed(1234 + args.seed)
    student.train()
    iterator, step, started = iter(dl), 0, time.monotonic()
    accumulated, microbatches = 0., 0

    def validate():
        values = []
        student.eval()
        devices = ([accelerator.device.index if accelerator.device.index is not None else torch.cuda.current_device()]
                   if accelerator.device.type == 'cuda' else [])
        try:
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                torch.manual_seed(args.seed + 10000 + accelerator.process_index)
                for index, batch in enumerate(vl):
                    if args.val_batches and index >= args.val_batches:
                        break
                    level = int(torch.randint(0, args.discrete_cd_N - 1, ()).item())
                    with torch.autocast(accelerator.device.type, dtype=torch.bfloat16):
                        loss = loss_for_batch(student, ema, teacher, batch, negative, sigmas, timesteps, level, args.guidance)
                    values.append(accelerator.gather_for_metrics(loss[None]).float().cpu())
        finally:
            student.train()
        losses = torch.cat(values)
        if not torch.isfinite(losses).all():
            raise FloatingPointError('Nonfinite validation CD loss')
        return losses.mean().item(), len(losses) * args.batch_size

    def save_weights(model, path):
        state = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            path.parent.mkdir(exist_ok=True, parents=True)
            temporary = path.with_suffix('.safetensors.tmp')
            st.save_file({k:v.detach().to(device='cpu', dtype=torch.bfloat16).contiguous() for k,v in state.items()}, str(temporary))
            temporary.replace(path)
        del state
        gc.collect()
        accelerator.wait_for_everyone()

    while step < args.max_steps:
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dl)
            batch = next(iterator)
        with accelerator.accumulate(student):
            level = int(torch.randint(0, args.discrete_cd_N - 1, (), generator=index_rng).item())
            with torch.autocast(accelerator.device.type, dtype=torch.bfloat16):
                loss = loss_for_batch(student, ema, teacher, batch, negative, sigmas, timesteps, level, args.guidance)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training CD loss')
            accumulated += float(loss.detach())
            microbatches += 1
            accelerator.backward(loss)
            grad_norm = accelerator.clip_grad_norm_(student.parameters(), 10) if accelerator.sync_gradients else None
            optimizer.step()
            optimizer.zero_grad()
        if not accelerator.sync_gradients or accelerator.optimizer_step_was_skipped:
            continue
        lr_schedule.step()
        ema_update(ema, student, decay=0 if step < args.ema_start else args.ema_decay)
        step += 1
        record = dict(step=step, cd_loss=accelerator.gather(torch.tensor([accumulated / microbatches], device=accelerator.device)).mean().item(),
                      grad_norm=float(grad_norm), sigma_t=float(sigmas[level]), sigma_next=float(sigmas[level + 1]),
                      elapsed_seconds=time.monotonic() - started)
        accumulated, microbatches = 0., 0
        if step % args.log_every == 0 or step == args.max_steps:
            log(f'step {step}/{args.max_steps} CD {record["cd_loss"]:.7f} grad_norm {record["grad_norm"]:.5f}')
        if step % args.val_every == 0 or step == args.max_steps:
            record['val_cd_loss'], record['val_samples'] = validate()
            log(f'validation step {step}: CD {record["val_cd_loss"]:.7f} samples {record["val_samples"]}')
        if accelerator.is_main_process:
            with (args.out / 'metrics.jsonl').open('a') as file:
                file.write(json.dumps(record) + '\n')
        if args.save_every and (step % args.save_every == 0 or step == args.max_steps):
            save_weights(ema, args.out / 'ema' / f'ema_step{step}.safetensors')
            if accelerator.is_main_process:
                files = sorted((args.out / 'ema').glob('ema_step*.safetensors'), key=lambda p:int(p.stem.split('step')[1]))
                for old in files[:-args.keep_ema]:
                    old.unlink()
                atomic_save(dict(step=step, ema=str(args.out / 'ema' / f'ema_step{step}.safetensors')),
                            args.out / 'progress.json')
            accelerator.wait_for_everyone()
            log(f'Saved EMA step {step}; retained latest {args.keep_ema}')
        if args.student_save_every and (step % args.student_save_every == 0 or step == args.max_steps):
            save_weights(student, args.out / 'dits' / f'dit_step{step}.safetensors')
            log(f'Saved student step {step}; retaining all student checkpoints')
    log('STAGE2_DONE')
    accelerator.end_training()


if __name__ == '__main__':
    main()
