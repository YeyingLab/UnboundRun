"""Magpie global-reference training with source-held-out validation (stage 0 or 1)."""
import argparse
import json
import os
from pathlib import Path
import time
import torch
from gamemaster.models.gamemaster_dit import GameMasterDiT, ti2v_5b_config, tiny_config
from gamemaster.flow_match import FlowMatchScheduler
from wancond.cond import attach_cond, load_official, cat_cond
from wancond.paths import DEFAULT_CHECKPOINT, check_checkpoint
from wancond.magpie_data import WanCondData, collate, cache_splits


def stage0_loss(model, sched, latent, cond, context, p_first, ref, per_sample=False):
    B, _, Fl = latent.shape[:3]
    dev = latent.device
    idx = sched.sample_timestep_ids(B, dev)
    noise = torch.randn_like(latent)
    noisy = sched.add_noise(latent, noise, idx)
    ts = sched.timesteps.to(dev, torch.float32)[idx][:, None].expand(B, Fl).clone()
    first = torch.rand(B, device=dev) < p_first
    noisy[first, :, 0] = latent[first, :, 0]
    ts[first, 0] = 0
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
        v = model(cat_cond(noisy, cond), ts, context, ref=ref)
    se = (v.float() - (noise - latent).float()).pow(2).mean(dim=(1, 3, 4))
    keep = torch.ones_like(se)
    keep[first, 0] = 0
    weighted = sched.training_weight(idx).float()[:, None] * se * keep
    if per_sample:
        return weighted.sum(1) / keep.sum(1).clamp(min=1)
    return weighted.sum() / keep.sum().clamp(min=1)


def stage1_loss(model, sched, latent, cond, context, ref, per_sample=False):
    B, _, Fl = latent.shape[:3]
    noise = torch.randn_like(latent)
    idx = sched.sample_pf_timestep_ids(B, Fl, latent.device, ar_order_bias=0)
    noisy = sched.add_noise_pf(latent, noise, idx)
    ts = sched.timesteps.to(latent.device, torch.float32)[idx]
    with torch.autocast(device_type=latent.device.type, dtype=torch.bfloat16):
        v = model(cat_cond(noisy, cond), ts, context, clean_x=cat_cond(latent, cond), aug_t=None, ref=ref)
    se = (v.float() - (noise - latent).float()).pow(2).mean(dim=(1, 3, 4))
    losses = (sched.training_weight(idx).float() * se).mean(1)
    return losses if per_sample else losses.mean()


def batch_loss(model, sched, batch, stage, p_first, per_sample=False):
    ref = dict(lat=batch['ref_lat'], slots=batch['ref_slots'], cover=batch['cover'])
    inputs = (model, sched, batch['latent'], batch['cond'], batch['context'])
    if stage == 0:
        return stage0_loss(*inputs, p_first, ref, per_sample)
    return stage1_loss(*inputs, ref, per_sample)


def validate(accel, model, scheduler, loader, args, stage):
    # A fixed validation RNG does not disturb the next training noise draw.
    devices = [accel.device.index if accel.device.index is not None else torch.cuda.current_device()] if accel.device.type == 'cuda' else []
    losses = []
    model.eval()
    try:
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            torch.manual_seed(args.seed + 10000 + accel.process_index)
            for index, batch in enumerate(loader):
                if args.val_batches and index >= args.val_batches:
                    break
                value = batch_loss(model, scheduler, batch, stage, args.p_first, True)
                losses.append(accel.gather_for_metrics(value).float().cpu())
    finally:
        model.train()
    if not losses:
        raise ValueError('Empty validation loader')
    values = torch.cat(losses)
    if not torch.isfinite(values).all():
        raise FloatingPointError('Nonfinite validation loss')
    return values.mean().item(), len(values)


def main(stage=0, dataset=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--lr_cond', type=float, default=1e-4)
    ap.add_argument('--batch_size', type=int, default=1)
    ap.add_argument('--grad_accum', type=int, default=1)
    ap.add_argument('--max_steps', type=int, default=10000 if stage == 0 else 6000)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--p_first', type=float, default=1. if dataset == 'parkour_v3' else .9)
    ap.add_argument('--save_every', type=int, default=1000, help='0 disables checkpoint saves')
    ap.add_argument('--log_every', type=int, default=20)
    ap.add_argument('--val_every', type=int, default=500)
    ap.add_argument('--val_batches', type=int, default=32, help='0 evaluates the complete held-out set')
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dry_run', action='store_true', help='use a tiny DiT, with the same real-data shapes')
    ap.add_argument('--init', help='load model weights; optimizer and warmup restart')
    ap.add_argument('--step0', type=int, default=0)
    a = ap.parse_args()
    if min(a.batch_size, a.grad_accum, a.log_every, a.val_every) < 1 or a.warmup < 0 or a.save_every < 0 or a.val_batches < 0 or not 0 <= a.p_first <= 1 or a.max_steps <= a.step0:
        ap.error('Invalid batch/interval/step/probability arguments')
    if stage == 1 and not a.init:
        ap.error('Stage 1 requires a stage-0 --init checkpoint')
    if dataset == 'parkour_v3':
        from wancond.parkour_training import check_training_cache
        check_training_cache(a.data)
        if a.p_first != 1.:
            ap.error('Parkour always supplies the first RGB frame: require --p_first 1')
        if (Path(a.out) / 'metrics.jsonl').exists() or (Path(a.out) / 'split.json').exists():
            ap.error('Training output already exists; choose a fresh --out directory')
    train, val = cache_splits(a.data)
    training, validation = WanCondData(a.data, train), WanCondData(a.data, val)
    if len(training) < a.batch_size:
        ap.error('Training split is smaller than batch_size')
    # Fail before loading the 5B model if an incomplete/stale first cache was supplied.
    training[0]
    validation[0]
    if not a.dry_run and not a.init:
        check_checkpoint(a.checkpoint, ('dit',))
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    accel = Accelerator(gradient_accumulation_steps=a.grad_accum, mixed_precision='bf16', step_scheduler_with_optimizer=False)
    set_seed(a.seed, device_specific=True)
    output = Path(a.out)
    output.mkdir(parents=True, exist_ok=True)

    def log(message):
        if accel.is_main_process:
            print(message, flush=True)
            with (output / 'train.log').open('a') as file:
                file.write(message + '\n')

    cfg = tiny_config() if a.dry_run else ti2v_5b_config()
    if a.dry_run or a.init:
        model = GameMasterDiT(**cfg, causal=stage == 1, zero_init_head=False)
    else:
        with torch.device('meta'):
            model = GameMasterDiT(**cfg, causal=stage == 1, zero_init_head=False)
        info = load_official(model, a.checkpoint)
        if info.missing_keys or info.unexpected_keys:
            raise ValueError(f'Official checkpoint mismatch: {info}')
        # FP32 master parameters prevent bf16 optimizer updates rounding to zero.
        model.float()
        log('Loaded official Wan2.2-TI2V-5B')
    attach_cond(model)
    if a.init:
        import safetensors.torch as st
        model.load_state_dict(st.load_file(a.init), strict=True)
        log(f'Initialized weights from {a.init}; optimizer restarts')
    model.use_gradient_checkpointing = True
    if accel.is_main_process:
        split_info = dict(train=train, val=val, args=vars(a), stage=stage)
        if dataset == 'parkour_v3':
            split_info.update(dataset=dataset, conditioning=['whitebox_video', 'clip_first_rgb', 'prompt'],
                              world_size=accel.num_processes)
        (output / 'split.json').write_text(json.dumps(split_info, indent=2))
    log(f'Stage {stage}; source train {len(train)}, val {len(val)}; world {accel.num_processes}')
    if dataset == 'parkour_v3':
        log('Parkour inputs: whitebox video + clip-first RGB global style image + prompt; p_first=1')
    dl = torch.utils.data.DataLoader(training, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers,
                                   collate_fn=collate, drop_last=False, pin_memory=accel.device.type == 'cuda')
    vl = torch.utils.data.DataLoader(validation, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers,
                                   collate_fn=collate, drop_last=False, pin_memory=accel.device.type == 'cuda')
    cond_params = [p for n, p in model.named_parameters() if n.startswith('cond_embedding')]
    base_params = [p for n, p in model.named_parameters() if not n.startswith('cond_embedding')]
    opt = torch.optim.AdamW([dict(params=base_params, lr=a.lr), dict(params=cond_params, lr=a.lr_cond)],
                            weight_decay=.01, betas=(.9 if stage == 0 else 0., .999))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1., (step + 1) / max(1, a.warmup)))
    model, opt, dl, vl, sch = accel.prepare(model, opt, dl, vl, sch)
    scheduler = FlowMatchScheduler(shift=5).to(accel.device)
    step, iterator, start = a.step0, iter(dl), time.time()
    model.train()
    accumulated_loss, accumulated_count = 0., 0
    while step < a.max_steps:
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dl)
            batch = next(iterator)
        with accel.accumulate(model):
            loss = batch_loss(model, scheduler, batch, stage, a.p_first)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            accumulated_loss += float(loss.detach())
            accumulated_count += 1
            accel.backward(loss)
            gn = accel.clip_grad_norm_(model.parameters(), 1.) if accel.sync_gradients else None
            opt.step()
            opt.zero_grad()
        if not accel.sync_gradients or accel.optimizer_step_was_skipped:
            continue
        sch.step()
        step += 1
        record = dict(step=step, train_loss=accel.gather(torch.tensor([accumulated_loss / accumulated_count], device=accel.device)).mean().item(),
                      grad_norm=float(gn), elapsed_seconds=time.time() - start)
        accumulated_loss, accumulated_count = 0., 0
        if step % a.log_every == 0 or step == a.max_steps:
            log(f'step {step}/{a.max_steps} loss {record["train_loss"]:.5f} grad_norm {record["grad_norm"]:.4f}')
        if step % a.val_every == 0 or step == a.max_steps:
            record['val_loss'], record['val_samples'] = validate(accel, model, scheduler, vl, a, stage)
            log(f'validation step {step}: loss {record["val_loss"]:.5f} samples {record["val_samples"]}')
        if accel.is_main_process:
            with (output / 'metrics.jsonl').open('a') as file:
                file.write(json.dumps(record) + '\n')
        if a.save_every and (step % a.save_every == 0 or step == a.max_steps):
            state = accel.get_state_dict(model)
            if accel.is_main_process:
                import safetensors.torch as st
                (output / 'dits').mkdir(exist_ok=True)
                destination = output / 'dits' / f'dit_step{step}.safetensors'
                st.save_file({k: v.detach().to(device='cpu', dtype=torch.bfloat16).contiguous() for k, v in state.items()}, str(destination) + '.tmp')
                os.replace(str(destination) + '.tmp', destination)
                log(f'Saved {destination}')
            accel.wait_for_everyone()
    log(f'STAGE{stage}_DONE')
    accel.end_training()


if __name__ == '__main__':
    main()
