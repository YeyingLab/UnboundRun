"""Magpie Self-Forcing DMD: causal student, bidirectional scores, aligned video/reference conditions."""
import argparse
import gc
import json
from pathlib import Path
import time

import safetensors.torch as st
import torch

from gamemaster.flow_match import FlowMatchScheduler
from gamemaster.models.gamemaster_dit import GameMasterDiT, tiny_config, ti2v_5b_config
from precompute_wan_magpie import atomic_save
from stage3_dmd.dmd_gm import self_forcing_rollout, dmd_generator_loss, critic_loss, ema_update
from wancond.cond import attach_cond
from wancond.magpie_data import WanCondData, cache_splits, collate


def load_model(config, path, causal, master=True):
    with torch.device('meta'):
        model = attach_cond(GameMasterDiT(**config, causal=causal, zero_init_head=False))
    model.load_state_dict(st.load_file(str(path)), strict=True, assign=True)
    model.rope = type(model.rope)(model.dim // model.num_heads, max_pos=1024)
    model = model.float() if master else model.to(dtype=torch.bfloat16)
    attach_cond(model)
    return model


def clip_grad(model):
    if hasattr(model, 'clip_grad_norm_'):
        return model.clip_grad_norm_(10.)
    return torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)


def training_loader(dataset, batch_size, num_workers, keep_partial=False):
    # Accelerate pads a partial distributed batch when drop_last=False. This also
    # keeps a two-clip Parkour preflight nonempty when distributed over four ranks.
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                      num_workers=num_workers, collate_fn=collate,
                                      pin_memory=True, drop_last=not keep_partial)


def main(dataset=None):
    is_parkour = dataset == 'parkour_v3'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--student_ckpt', type=Path, required=True)
    parser.add_argument('--teacher_ckpt', type=Path, required=True)
    parser.add_argument('--max_steps', type=int, default=500)
    parser.add_argument('--lr', type=float, default=2e-6)
    parser.add_argument('--lr_critic', type=float, default=1e-6)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--denoise_list', default='1000,250')
    parser.add_argument('--num_gen_frames', type=int, default=20)
    parser.add_argument('--grad_horizon', type=int, default=20)
    parser.add_argument('--kv_window', type=int, default=19)
    parser.add_argument('--sink_size', type=int, default=1)
    parser.add_argument('--rope_cap', type=int, default=20)
    parser.add_argument('--critic_steps', type=int, default=5)
    parser.add_argument('--ema_decay', type=float, default=.99)
    parser.add_argument('--ema_start', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--save_every', type=int, default=100, help='EMA/critic interval; 0 disables')
    parser.add_argument('--student_save_every', type=int, default=100, help='Retain every student at this interval and final step; 0 disables')
    parser.add_argument('--keep_aux', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--log_every', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dry_run', action='store_true', help='tiny architecture, real Magpie cache (matching tiny checkpoints required)')
    args = parser.parse_args()
    denoise = [float(v) for v in args.denoise_list.split(',')]
    if (min(args.max_steps, args.num_gen_frames, args.grad_horizon, args.critic_steps, args.keep_aux,
            args.batch_size, args.log_every, args.kv_window, args.sink_size) < 1
            or args.grad_horizon > args.num_gen_frames or args.num_gen_frames > 20
            or args.rope_cap != args.kv_window + args.sink_size or args.rope_cap > 20
            or min(args.save_every, args.student_save_every, args.warmup, args.ema_start, args.num_workers) < 0
            or not 0 <= args.ema_decay < 1 or not denoise or denoise[0] != 1000
            or any(not 0 < t <= 1000 for t in denoise)
            or any(a <= b for a, b in zip(denoise, denoise[1:]))):
        parser.error('Invalid DMD settings or rollout beyond available aligned conditions')
    if is_parkour:
        from wancond.parkour_training import check_training_cache
        check_training_cache(args.data)
        if (args.out / 'split.json').exists() or (args.out / 'metrics.jsonl').exists():
            parser.error('Training output exists; choose a fresh directory')
    train, val = cache_splits(args.data)
    dataset = WanCondData(args.data, train)
    if dataset[0]['latent'].shape[1] < 1 + args.num_gen_frames:
        raise ValueError('Insufficient cached condition frames')
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    accelerator = Accelerator(mixed_precision='bf16', step_scheduler_with_optimizer=False)
    # Every rank starts identical even in dry runs; rollout exit/gradient-window draw
    # is synchronized separately, so FSDP executes the same collectives on all ranks.
    set_seed(args.seed)
    args.out.mkdir(exist_ok=True, parents=True)
    if (args.out / 'metrics.jsonl').exists():
        raise RuntimeError('Refusing to overwrite existing training metrics')

    def log(message):
        if accelerator.is_main_process:
            print(message, flush=True)
            with (args.out / 'train.log').open('a') as file:
                file.write(message + '\n')

    config = tiny_config() if args.dry_run else ti2v_5b_config()
    student = load_model(config, args.student_ckpt, True)
    critic = load_model(config, args.teacher_ckpt, False)
    teacher = load_model(config, args.teacher_ckpt, False, master=False).eval().requires_grad_(False)
    ema = load_model(config, args.student_ckpt, True).eval().requires_grad_(False)
    student.use_gradient_checkpointing = critic.use_gradient_checkpointing = True
    if accelerator.is_main_process:
        split_info = dict(stage=3, train=train, val=val, world_size=accelerator.num_processes,
                         args={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                         self_rollout_frames=args.num_gen_frames, anchor_frames=1,
                         scoring='bidirectional teacher/critic; clean first frame; shared timestep',
                         validation='finite losses/gradients, aligned conditions, no video inference during training')
        if is_parkour:
            split_info.update(dataset='parkour_v3', conditioning=['whitebox_video', 'clip_first_rgb', 'prompt'])
        atomic_save(split_info, args.out / 'split.json')
    log(f'Stage 3 DMD; student/EMA <- {args.student_ckpt}; bidirectional teacher/critic <- {args.teacher_ckpt}')
    log(f'train={len(train)}, preserved held-out val={len(val)}, world={accelerator.num_processes}; '
        f'rollout={args.num_gen_frames} + one real anchor; denoise={denoise}; grad_horizon={args.grad_horizon}; critic_steps={args.critic_steps}')
    dl = training_loader(dataset, args.batch_size, args.num_workers, keep_partial=is_parkour)
    opt_g = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=.01, betas=(0.0, .999))
    opt_c = torch.optim.AdamW(critic.parameters(), lr=args.lr_critic, weight_decay=.01, betas=(0.0, .999))
    warmup = lambda step: min(1., (step + 1) / max(1, args.warmup))
    lr_g = torch.optim.lr_scheduler.LambdaLR(opt_g, warmup)
    lr_c = torch.optim.lr_scheduler.LambdaLR(opt_c, warmup)
    student, critic, teacher, ema, opt_g, opt_c, dl, lr_g, lr_c = accelerator.prepare(
        student, critic, teacher, ema, opt_g, opt_c, dl, lr_g, lr_c)
    if [p.shape for p in student.parameters()] != [p.shape for p in ema.parameters()]:
        raise RuntimeError('Student and EMA shards differ')
    scheduler = FlowMatchScheduler(shift=5).to(accelerator.device)
    negative = torch.load(Path(args.data) / 'text_table.pt', map_location='cpu', weights_only=True)['emb'][''][None].to(accelerator.device, torch.bfloat16)
    student.train()
    critic.train()
    iterator, started = iter(dl), time.monotonic()

    def save_weights(model, folder, prefix, step, keep=None):
        state = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            path = args.out / folder / f'{prefix}_step{step}.safetensors'
            path.parent.mkdir(exist_ok=True, parents=True)
            temporary = path.with_suffix('.safetensors.tmp')
            st.save_file({k:v.detach().to(device='cpu', dtype=torch.bfloat16).contiguous() for k,v in state.items()}, str(temporary))
            temporary.replace(path)
            if keep is not None:
                files = sorted(path.parent.glob(f'{prefix}_step*.safetensors'), key=lambda p:int(p.stem.split('step')[1]))
                for old in files[:-keep]:
                    old.unlink()
        del state
        gc.collect()
        accelerator.wait_for_everyone()

    for step in range(1, args.max_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dl)
            batch = next(iterator)
        total = args.num_gen_frames + 1
        cond = batch['cond'][:, :, :total]
        initial = batch['latent'][:, :, :1]
        ref = dict(lat=batch['ref_lat'], slots=batch['ref_slots'], cover=batch['cover'][:, :total])
        # Same rollout control RNG on all ranks; remaining noise and score timesteps
        # become rank-specific after rollout, without changing forward/backward counts.
        rollout_rng = torch.Generator(device=accelerator.device).manual_seed(args.seed + step * 1009)
        with torch.autocast(accelerator.device.type, dtype=torch.bfloat16):
            generated, mask = self_forcing_rollout(student, initial, batch['context'], args.num_gen_frames,
                denoise, args.grad_horizon, scheduler, gen=rollout_rng, kv_window=args.kv_window,
                sink_size=args.sink_size, rope_cap=args.rope_cap, score_last_k=args.num_gen_frames,
                reanchor_every=0, cond=cond, ref=ref)
            loss_g, glog = dmd_generator_loss(teacher, critic, generated, batch['context'],
                negative.expand(initial.shape[0], -1, -1), mask, scheduler, real_guidance_scale=1., cond=cond, ref=ref)
        if not torch.isfinite(loss_g):
            raise FloatingPointError('Nonfinite DMD generator loss')
        value_g = float(loss_g.detach())
        accelerator.backward(loss_g)
        norm_g = clip_grad(student)
        if not torch.isfinite(norm_g):
            raise FloatingPointError('Nonfinite student gradient')
        opt_g.step()
        opt_g.zero_grad(set_to_none=True)
        lr_g.step()
        ema_update(ema, student, 0. if step <= args.ema_start else args.ema_decay)
        detached = generated.detach()
        del generated, loss_g
        critic_values = []
        for critic_index in range(args.critic_steps):
            score_rng = torch.Generator(device=accelerator.device).manual_seed(args.seed + 1000000 + step * 101 + critic_index * 7 + accelerator.process_index)
            with torch.autocast(accelerator.device.type, dtype=torch.bfloat16):
                loss_c, _ = critic_loss(critic, detached, batch['context'], scheduler, gen=score_rng, cond=cond, ref=ref)
            if not torch.isfinite(loss_c):
                raise FloatingPointError('Nonfinite critic loss')
            accelerator.backward(loss_c)
            norm_c = clip_grad(critic)
            if not torch.isfinite(norm_c):
                raise FloatingPointError('Nonfinite critic gradient')
            opt_c.step()
            opt_c.zero_grad(set_to_none=True)
            critic_values.append(float(loss_c.detach()))
        lr_c.step()
        # First DMD gradient is zero when critic == teacher, as intended. It becomes
        # informative as the critic learns the student's generated distribution.
        record = dict(step=step, dmd_loss=value_g, dmd_grad_norm=glog['dmd_grad_norm'], student_grad_norm=float(norm_g),
                      critic_grad_norm=float(norm_c), critic_loss=sum(critic_values) / len(critic_values),
                      self_rollout_frames=args.num_gen_frames, grad_frames=int(mask.sum()),
                      denoise_steps=len(denoise), elapsed_seconds=time.monotonic() - started,
                      max_memory_gib=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.)
        gathered = accelerator.gather(torch.tensor([record['critic_loss'], record['dmd_grad_norm']], device=accelerator.device)).reshape(-1, 2).mean(0)
        record['critic_loss'], record['dmd_grad_norm'] = gathered.cpu().tolist()
        if accelerator.is_main_process:
            with (args.out / 'metrics.jsonl').open('a') as file:
                file.write(json.dumps(record) + '\n')
        if step % args.log_every == 0 or step == 1 or step == args.max_steps:
            log(f'step {step}/{args.max_steps} DMD_grad {record["dmd_grad_norm"]:.6f} critic {record["critic_loss"]:.6f} '
                f'grad_g {record["student_grad_norm"]:.5f} grad_c {record["critic_grad_norm"]:.5f} peak {record["max_memory_gib"]:.2f} GiB')
        if args.save_every and (step % args.save_every == 0 or step == args.max_steps):
            save_weights(ema, 'ema', 'ema', step, args.keep_aux)
            save_weights(critic, 'critic', 'critic', step, args.keep_aux)
            log(f'Saved EMA/critic step {step}; keep latest {args.keep_aux} each')
        if args.student_save_every and (step % args.student_save_every == 0 or step == args.max_steps):
            save_weights(student, 'dits', 'dit', step)
            log(f'Saved student step {step}; retain all student checkpoints')
    log('STAGE3_DONE')
    accelerator.end_training()


if __name__ == '__main__':
    main()
