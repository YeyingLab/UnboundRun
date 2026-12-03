"""Causal consistency distillation used to initialize the few-step renderer.

Adapted from thu-ml/Causal-Forcing++ (Apache-2.0), specifically
model/naive_consistency.py, using this project's channels-first Wan conventions,
clean first frame and aligned per-frame text. The causal teacher takes one Euler
step to supervise consistency between the student and its EMA at adjacent noise
levels. No offline ODE-pair dataset is required.

Run the Parkour stage with python -m unboundrun.training.stage2. See docs/TRAINING.md
for stage initialization and configs/training/accelerate_fsdp_dmd.yaml for the three-model
FSDP configuration. Parameter names and the underlying loss are unchanged.
"""
import os
import sys

import torch
import torch.nn.functional as F

GM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, GM)
from gamemaster.models.gamemaster_dit import GameMasterDiT, ti2v_5b_config, tiny_config
from gamemaster.flow_match import FlowMatchScheduler


# ───────────────────────── consistency axis + noising ─────────────────────────

def cd_axis(sched, n, dev):
    """Discrete consistency axis: N sigmas/timesteps (descending, shift-warped). Returns
    (sigmas[N], timesteps[N]) on dev. sigmas[0]~1 (high noise) -> sigmas[N-1]~0.1 (low)."""
    sched.set_timesteps(num_inference_steps=n, denoising_strength=1.0, device=dev)
    return sched.infer_sigmas.to(dev, torch.float32), sched.infer_timesteps.to(dev, torch.float32)


def _per_frame_t(t_val, B, Fl, dev):
    """[B,Fl] per-frame timestep, frame0 clean (t=0), frames 1..F-1 at t_val."""
    ts = torch.full((B, Fl), float(t_val), device=dev, dtype=torch.float32)
    ts[:, 0] = 0.0
    return ts


def noise_clip(clip, sigma, noise):
    """latent_t = (1-sigma)*clip + sigma*noise, frame0 forced clean. sigma: scalar tensor."""
    latent = (1 - sigma) * clip + sigma * noise
    f0 = (torch.arange(clip.shape[2], device=clip.device) == 0).view(1, 1, -1, 1, 1)
    return torch.where(f0, clip, latent)


def _keep_frame0(x, clip):
    f0 = (torch.arange(clip.shape[2], device=clip.device) == 0).view(1, 1, -1, 1, 1)
    return torch.where(f0, clip, x)


# ───────────────────────── CD generator loss ─────────────────────────

def cd_generator_loss(student, ema, teacher, clip, context, uncond, sigmas, tsteps,
                      idx, real_guidance_scale, gen=None, teacher_forcing=False, cond=None, ref=None):
    """Consistency-distillation loss (see module docstring). Returns (loss, log).

    teacher_forcing (CF/CF++ parity, naive_consistency.py:110-136): pass the UNMODIFIED clean GT
    clip as a clean_x context channel into ALL forwards (teacher cond/uncond, student, EMA). The
    clean prefix is invariant across the consistency step — only the noisy `x` and timestep change
    (the EMA takes x=latent_tn but clean_x stays the original `clip`). clean_x=None ⇒ the model's
    Diffusion-Forcing path (current behavior, byte-identical). No permute: we are channels-first
    end-to-end (unlike CF's wan_wrapper.py:259)."""
    B, C, Fl = clip.shape[:3]
    dev = clip.device
    cx = clip if teacher_forcing else None                       # CF clean_x = the GT clean clip
    if cond is not None:
        from wancond.cond import cat_cond
        if cx is not None:
            cx = cat_cond(cx, cond)

    def predict(model, latent, timestep, text):
        inputs = cat_cond(latent, cond) if cond is not None else latent
        kwargs = {'clean_x': cx}
        if ref is not None:
            kwargs['ref'] = ref
        return model(inputs, timestep, text, **kwargs)
    sig_t, sig_tn = sigmas[idx], sigmas[idx + 1]                 # scalar tensors (sig_tn < sig_t)
    t_val, tn_val = float(tsteps[idx]), float(tsteps[idx + 1])
    s_t = sig_t.view(1, 1, 1, 1, 1)
    s_tn = sig_tn.view(1, 1, 1, 1, 1)

    noise = torch.randn(clip.shape, device=dev, dtype=clip.dtype, generator=gen)
    latent_t = noise_clip(clip, s_t, noise)
    ts_t = _per_frame_t(t_val, B, Fl, dev)
    ts_tn = _per_frame_t(tn_val, B, Fl, dev)

    # teacher single Euler step t -> t_next (CFG); cfg==1 => only conditional forward needed
    with torch.no_grad():
        v_c = predict(teacher, latent_t, ts_t, context)
        if abs(real_guidance_scale - 1.0) < 1e-6:
            v_pred = v_c
        else:
            v_u = predict(teacher, latent_t, ts_t, uncond)
            v_pred = v_u + real_guidance_scale * (v_c - v_u)
        latent_tn = latent_t + (s_tn - s_t) * v_pred             # Euler to lower noise
        latent_tn = _keep_frame0(latent_tn, clip)

    # student consistency x0 at t (carries grad)
    v_s = predict(student, latent_t, ts_t, context)
    cm_t = latent_t - s_t * v_s
    # EMA consistency x0 at t_next (no grad); CF: x=latent_tn but clean_x stays the original clip
    with torch.no_grad():
        v_e = predict(ema, latent_tn, ts_tn, context)
        cm_tn = latent_tn - s_tn * v_e

    loss = F.mse_loss(cm_t[:, :, 1:].float(), cm_tn[:, :, 1:].detach().float())
    return loss, {"cd_loss": loss.item(), "sigma_t": float(sig_t), "sigma_tn": float(sig_tn)}


# ───────────────────────── generator EMA (FSDP use_orig_params) ─────────────────────────

@torch.no_grad()
def ema_update(ema, student, decay):
    """Per-shard EMA. With fsdp_use_orig_params=true both models expose the SAME original
    Parameters in identical order, sharded identically -> zip is exact. decay<=0 => hard copy."""
    for pe, p in zip(ema.parameters(), student.parameters()):
        if decay <= 0.0:
            pe.data.copy_(p.data)
        else:
            pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


# ───────────────────────── CPU smoke ─────────────────────────



# ───────────────────────── trainer (Stage 2, Option B) — 3-model FSDP ─────────────────────────
