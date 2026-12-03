"""Self-forcing rollout and distribution-matching losses for the causal renderer.

The causal student uses committed KV history. Frozen teacher and trainable critic
score full clips with channels-first Wan latents, aligned per-frame text and a clean
first frame. The loss and rollout preserve whitebox and style-reference conditions.
Run the Parkour stage with python -m unboundrun.training.stage3; see docs/TRAINING.md.
"""
from collections import UserDict
import os
import sys

import torch
import torch.nn.functional as F

GM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, GM)
from gamemaster.models.gamemaster_dit import GameMasterDiT, ti2v_5b_config, tiny_config
from gamemaster.flow_match import FlowMatchScheduler


# ───────────────────────── alignment gate (the "don't repeat the bug" asserts) ─────────────────────────

def _assert_native_scoring(latent, ts_pf, context):
    """Fail-fast before any teacher/critic forward. Asserts 1&2 (no frame_ids / no streaming
    self_mask) are guaranteed by construction — GameMasterDiT has no such params. These guard
    the INPUTS: channels-first, C9 per-frame context, frame0-clean + frames 1..N share one t."""
    B, C, Fl = latent.shape[:3]
    assert C == 48, f"[gate] channels-first [B,48,F,H,W] required, got {tuple(latent.shape)}"
    assert context.dim() == 3 or (context.dim() == 4 and context.shape[1] == Fl), \
        f"[gate] shared or aligned per-frame text required, got {tuple(context.shape)}"
    assert (ts_pf[:, 0] == 0).all(), "[gate] frame0 must be clean (t=0)"
    assert torch.allclose(ts_pf[:, 1:], ts_pf[:, 1:2].expand_as(ts_pf[:, 1:])), \
        "[gate] frames 1..N must share one sampled timestep (native TI2V)"


def _sample_dmd_timestep(B, sched, dev, gen=None):
    """One shared timestep id per sample (the scheduler timesteps are already shift-warped);
    clamp to [0.02,0.98]*1000 -> indices via nearest."""
    n = sched.timesteps.shape[0]
    lo, hi = int(0.02 * n), int(0.98 * n)
    return torch.randint(lo, hi, (B,), device=dev, generator=gen)


def _ti2v_noise(clip, sched, dev, gen=None):
    """Native TI2V noising == ode_init_gm / scripts/train.py: frame0 clean (t=0), frames 1..F-1
    noised at ONE shared sampled t. Returns (noisy, ts_pf[B,F], sigma[B], idx[B])."""
    B, C, Fl = clip.shape[:3]
    idx = _sample_dmd_timestep(B, sched, dev, gen)
    noise = torch.randn(clip.shape, device=dev, dtype=clip.dtype, generator=gen)
    noisy = sched.add_noise(clip, noise, idx)
    ts_pf = sched.timesteps.to(dev, torch.float32)[idx][:, None].expand(B, Fl).clone()
    ts_pf[:, 0] = 0.0
    f0 = (torch.arange(Fl, device=dev)[None, :] == 0).view(1, 1, Fl, 1, 1)
    noisy = torch.where(f0, clip, noisy)                      # frame0 = clean
    sigma = sched.sigmas.to(dev, torch.float32)[idx]          # [B]
    return noisy, ts_pf, sigma, noise


# ───────────────────────── self-forcing rollout (student generates a clip) ─────────────────────────

def self_forcing_rollout(student, initial_latent, prompt_embeds, num_gen_frames,
                         denoising_steps, grad_horizon, sched, gen=None,
                         kv_window=17, rope_cap=20, sink_size=3, score_last_k=None,
                         vae=None, reanchor_every=16, reanchor_win=6, cond=None, ref=None):
    """Student autoregressively generates `num_gen_frames` frames from `initial_latent` via the
    KV-cache forward, conditioning on its OWN committed frames (self-forcing). Only a window of
    `grad_horizon` frames retains autograd (bounds memory).
      initial_latent: [B,C,1,H,W] real clean start (clip frame 0)
      prompt_embeds:  [B, 1+N, L, 4096] FULL-clip per-frame prompts (frame k uses [:,k])  (C9)
    WINDOWED (inference-aligned) rollout: the KV cache is built with kv_window/rope_cap/sink_size
    so the deployed sliding geometry (eviction past sink+kv_window) is actually trained. The
    sliding read (gamemaster_dit.py:201) is ON the autograd graph (only the COMMITTED cache write
    at :208-209 is .detach()ed, gated by commit=True) -> grad flows through the windowed transient
    (commit=False) pass exactly as in the absolute path. BACKWARD-COMPATIBLE: kv_window<=0 falls
    back to the OLD bare init_kv_cache() (absolute/unbounded), zero behavior change.
    score_last_k: if set, PIN the grad window to the last K generated frames (tail), so autograd
    frames land on post-eviction frames (CF base.py:154-167); else use the OLD random window.
    VAE RE-ANCHOR (CF base.py:154-167, Rolling-Forcing): if vae is given and reanchor_every>0,
    every R=reanchor_every committed frames the committed-as-context latent is projected back onto
    the VAE manifold (decode a W_dec=reanchor_win-latent WINDOW -> keep ONLY the last pixel frame ->
    re-encode that 1 frame -> re-commit it DETACHED), so the conditioning never drifts off-manifold
    over a long rollout (the darken/wash root cause). The whole op is under no_grad + .detach() ==
    CF gradient_mask[:, :block]=False (re-anchored frame is DETACHED context, never a scored grad
    frame). BACKWARD-COMPATIBLE: reanchor_every<=0 (or vae=None) reproduces the OLD no-re-anchor path.
    Returns: generated [B,C,1+N,H,W] (frame0=real start), grad_mask [1+N] bool."""
    B, C, _, Hh, Ww = initial_latent.shape
    dev = initial_latent.device
    if vae is not None:
        assert B == 1, f"[re-anchor] decode/encode hardcodes batch index 0; require B==1, got {B} (BUG-3)"
    total = 1 + num_gen_frames
    if cond is not None and tuple(cond.shape) != (B, C, total, Hh, Ww):
        raise ValueError('Rollout requires one real aligned condition frame for every output frame')
    if ref is not None and ref['cover'].shape[1] != total:
        raise ValueError('Reference gate must cover the complete rollout')
    if ref is not None and prompt_embeds.ndim != 3:
        raise ValueError('Reference rollout requires shared clip text')
    if cond is not None and vae is not None and reanchor_every > 0:
        raise ValueError('Parkour rollout uses no VAE re-anchor')
    nsteps = len(denoising_steps)
    sig = sched.sigmas.to(dev, torch.float32)
    tsteps = sched.timesteps.to(dev, torch.float32)

    def _sigma_of(tsv):
        if cond is not None:
            return float(tsv) / sched.num_train_timesteps
        return sig[int(torch.argmin((tsteps - float(tsv)).abs()))]

    # init_kv_cache lives on the bare module (FSDP wraps forward(), not custom methods)
    bare = student.module if hasattr(student, "module") else student
    # WINDOWED (inference-aligned): pass kv_window/rope_cap/sink_size so the sliding geometry is
    # trained. BACKWARD-COMPATIBLE: kv_window<=0 (or unset via the caller) -> OLD bare/absolute call.
    if kv_window is not None and kv_window > 0:
        cache = bare.init_kv_cache(kv_window=kv_window, rope_cap=rope_cap, sink_size=sink_size)
    else:
        cache = bare.init_kv_cache()
    # FSDP recursively rebuilds dict/list inputs while casting them, dropping
    # in-place KV commits and reference capture performed inside wrapped forward.
    # An opaque mutable mapping keeps ONE cache shared by root and block wrappers;
    # its tensors are already created in the attention compute dtype.
    cache = UserDict(cache)
    # X-Cache (cross-frame block-residual reuse): built ONLY when GM_XCACHE=1; else None ⇒ every
    # student() forward below is byte-identical to today. CAUTION: X-Cache stores DETACHED residuals,
    # so a cache HIT on a grad-carrying frame would cut autograd through that block. This is an
    # INFERENCE-ONLY accelerator — do NOT set GM_XCACHE during DMD training. Default (unset) is safe.
    xcache = bare.init_xcache() if os.environ.get("GM_XCACHE") == "1" else None
    from wancond.cond import cat_cond
    from wancond.ref import ref_allow

    def ctx_at(k):
        return prompt_embeds if prompt_embeds.ndim == 3 else prompt_embeds[:, k:k + 1]

    def input_at(x, k):
        return cat_cond(x, cond[:, :, k:k + 1]) if cond is not None else x

    if ref is not None:
        with torch.no_grad():
            student(initial_latent, torch.zeros(B, device=dev), prompt_embeds,
                    kv_cache=cache, ref=ref)
        ref_allow(cache, ref['cover'][:, :1], ref['slots'])
    # commit frame0 (real clean start) as context — its own prompt, t=0.
    # NB: call via forward(..., kv_cache=) so FSDP's param all-gather fires (not forward_frame directly).
    with torch.no_grad():
        student(input_at(initial_latent, 0), torch.zeros(B, device=dev),
                ctx_at(0), frame_index=0, kv_cache=cache, commit=True)
    frame_list = [initial_latent[:, :, 0:1].detach()]

    # grad window + random exit step (same_step_across_blocks).
    # When score_last_k is set, BIAS the (still grad_horizon-wide) window INTO the scored tail so
    # the autograd frames are scored frames (else dmd eval_idx ∩ grad_mask is empty -> silent 0 loss,
    # see RISK in dmd_generator_loss). Tail span = last K generated frames = [1+N-K, total).
    if score_last_k is not None:
        tail_start = max(1, total - score_last_k)               # first scored generated frame
        lo = tail_start                                          # grad_start in [tail_start, total-grad_horizon]
        hi = max(tail_start, total - grad_horizon)
        grad_start = int(torch.randint(lo, hi + 1, (1,), device=dev, generator=gen).item())
    else:
        max_grad_start = max(1, total - grad_horizon)           # OLD random window over the whole rollout
        grad_start = int(torch.randint(1, max_grad_start + 1, (1,), device=dev, generator=gen).item())
    grad_end = grad_start + grad_horizon
    exit_step = int(torch.randint(0, nsteps, (1,), device=dev, generator=gen).item())

    for k in range(1, total):
        ctx_k = ctx_at(k)
        if ref is not None:
            ref_allow(cache, ref['cover'][:, k:k + 1], ref['slots'])
        noisy = torch.randn(B, C, 1, Hh, Ww, device=dev, dtype=initial_latent.dtype, generator=gen)
        in_window = (grad_start <= k < grad_end)
        den = None
        for si, tsv in enumerate(denoising_steps):
            is_exit = (si == exit_step)
            grad_on = in_window and is_exit
            ts_k = torch.full((B,), float(tsv), device=dev)
            with (torch.enable_grad() if grad_on else torch.no_grad()):
                v = student(input_at(noisy, k), ts_k, ctx_k, frame_index=k, kv_cache=cache, commit=False,
                            step_index=si, xcache=xcache)
                den = noisy - _sigma_of(tsv) * v               # x0 estimate
            if is_exit:
                break
            nxt = denoising_steps[si + 1]                      # re-noise x0 -> next level (detached)
            ns = _sigma_of(nxt)
            noisy = (1 - ns) * den.detach() + ns * torch.randn(den.shape, device=dev, dtype=den.dtype, generator=gen)
        frame_list.append(den)                                # carries grad iff in_window
        # ── VAE RE-ANCHOR (CF base.py:154-167): on a re-anchor frame, COMMIT THE MANIFOLD ANCHOR
        #    *INSTEAD OF* the raw few-step den (NOT in addition — the sliding commit is APPEND-only
        #    [gamemaster_dit.py:203 torch.cat], so a second commit at the same frame_index doubles
        #    frame k in the cache, inflating n_cached and corrupting RoPE(f_start=tpos-R)/eviction for
        #    the rest of the rollout: BUG-1). Decode a WINDOW (our Wan2.2 VAE is causal/4x-temporal ->
        #    a 1-latent decode is NOT identity & injects drift), keep ONLY the last fully-receptive
        #    pixel frame, re-encode -> ONE manifold latent, commit it DETACHED (gradient-masked
        #    context == CF gradient_mask[:, :block]=False). channels-first throughout (our vae list API
        #    drops batch -> [C,F,H,W], no transpose). GUARD: only on non-grad frames (not in_window)
        #    so we never replace a grad-carrying scored frame with a detached anchor. ──
        do_reanchor = (vae is not None and reanchor_every > 0 and (k % reanchor_every == 0)
                       and k >= reanchor_win and not in_window)
        with torch.no_grad():
            if do_reanchor:
                win = torch.cat(frame_list[k - reanchor_win + 1: k + 1], dim=2)   # [B,48,Wd,h,w] committed clean
                pix = vae.decode([win[0].float()])[0]                             # [3,T,H,W] T=4*Wd-3 (rollout.py:144)
                last_pix = pix[:, -1:, :, :]                                       # [3,1,H,W] KEEP LAST PIXEL FRAME ONLY
                anchor = vae.encode([last_pix])[0].unsqueeze(0).to(initial_latent.dtype).detach()  # [B,48,1,h,w]
                frame_list[k] = anchor                                            # output[k] + committed context both = manifold latent
                commit_lat = anchor
            else:
                commit_lat = den.detach()
            student(input_at(commit_lat, k), torch.zeros(B, device=dev), ctx_k,  # commit EXACTLY ONCE per frame_index
                    frame_index=k, kv_cache=cache, commit=True)

    generated = torch.cat(frame_list, dim=2)                  # [B,C,1+N,H,W]
    grad_mask = torch.tensor([grad_start <= k < grad_end for k in range(total)], device=dev)
    return generated, grad_mask


# ───────────────────────── DMD generator loss (distribution matching) ─────────────────────────

def dmd_generator_loss(teacher, critic, generated, prompt_embeds, uncond_embeds,
                       grad_mask, sched, real_guidance_scale=3.0, gen=None, cond=None, ref=None):
    """DMD: push the student's generated frames toward the teacher's distribution.
    Noise the FULL generated clip TI2V-style; teacher(CFG) + critic score it (native bidir);
    g = pred_fake - pred_real (x0 space); 0.5*MSE surrogate whose grad == normalized g, applied
    on the grad-window frames (which carry student autograd)."""
    B, C, Fl = generated.shape[:3]
    dev = generated.device
    eval_idx = torch.nonzero(grad_mask, as_tuple=False).flatten()
    eval_idx = eval_idx[eval_idx >= 1]                        # never frame0
    if not eval_idx.numel():
        raise ValueError('DMD requires at least one scored frame carrying student gradients')
    from wancond.cond import cat_cond
    def predict(model, x, ts, ctx):
        return model(cat_cond(x, cond) if cond is not None else x, ts, ctx, **({'ref': ref} if ref is not None else {}))
    with torch.no_grad():
        noisy, ts_pf, sigma, _ = _ti2v_noise(generated.detach(), sched, dev, gen)
        sig = sigma.view(B, 1, 1, 1, 1)
        _assert_native_scoring(generated, ts_pf, prompt_embeds)
        # teacher real-score. CFG=1.0 IRON RULE (gm-cfg-no-dropout): the bidir teacher was SFT'd
        # WITHOUT text-dropout, so the null-text (uncond) forward is OOD. At scale==1.0 use cond-only
        # and SKIP the uncond forward entirely (mirrors cd_gm.py); only apply standard CFG for scale>1.
        v_real_c = predict(teacher, noisy, ts_pf, prompt_embeds)
        x0_real_c = noisy - sig * v_real_c
        if abs(real_guidance_scale - 1.0) < 1e-6:
            pred_real = x0_real_c                             # cond-only (no OOD null-text forward)
        else:
            x0_real_u = noisy - sig * predict(teacher, noisy, ts_pf, uncond_embeds)
            pred_real = x0_real_u + real_guidance_scale * (x0_real_c - x0_real_u)  # standard CFG
        # critic fake-score
        v_fake = predict(critic, noisy, ts_pf, prompt_embeds)
        pred_fake = noisy - sig * v_fake
        # DMD gradient in x0 space (per-frame), normalized per-sample over eval frames
        raw_grad = pred_fake - pred_real                      # [B,C,F,H,W]
        p_real = generated.detach() - pred_real
        normalizer = p_real[:, :, eval_idx].abs().mean(dim=[1, 2, 3, 4], keepdim=True).clamp(min=1e-2)
        grad = torch.nan_to_num(raw_grad / normalizer)
    # 0.5*MSE surrogate: d/d generated == grad, only on grad-window frames
    target = (generated - grad).detach()
    g = generated[:, :, eval_idx].float()
    t = target[:, :, eval_idx].float()
    loss = 0.5 * F.mse_loss(g, t)
    return loss, {"dmd_grad_norm": grad[:, :, eval_idx].norm().item()}


# ───────────────────────── critic loss (fake-score learns the student distribution) ─────────────────────────

def critic_loss(critic, generated, prompt_embeds, sched, gen=None, cond=None, ref=None):
    """Critic learns to flow-denoise the student's OWN generated frames (native flow-matching),
    so its score is a valid fake-distribution score for the DMD term. Generation is detached."""
    B, C, Fl = generated.shape[:3]
    dev = generated.device
    clip = generated.detach()
    noisy, ts_pf, sigma, noise = _ti2v_noise(clip, sched, dev, gen)
    _assert_native_scoring(clip, ts_pf, prompt_embeds)
    from wancond.cond import cat_cond
    v_fake = critic(cat_cond(noisy, cond) if cond is not None else noisy, ts_pf, prompt_embeds,
                    **({'ref': ref} if ref is not None else {}))
    target = noise - clip                                     # v = eps - x0 (x0 = generated)
    loss = F.mse_loss(v_fake[:, :, 1:].float(), target[:, :, 1:].float())   # frames 1..F-1
    return loss, {"critic_loss": loss.item()}


# ───────────────────────── CPU smoke (verify shapes + grad flow + math, no GPU/FSDP) ─────────────────────────



# ───────────────────────── trainer (Stage 2b) — 3-model FSDP, alternating critic/generator ─────────────────────────



@torch.no_grad()
def ema_update(ema, student, decay):
    """Per-shard generator EMA (CF++/ReactiveGWM deploy the EMA; Stage-2 CD does too). With
    fsdp_use_orig_params=true both models expose the SAME original Parameters in identical order,
    sharded identically -> zip is exact. decay<=0 => hard copy. (cd_gm.py:ema_update mirror.)"""
    for pe, p in zip(ema.parameters(), student.parameters()):
        if decay <= 0.0:
            pe.data.copy_(p.data)
        else:
            pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
