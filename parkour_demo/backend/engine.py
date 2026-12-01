"""Resident Stage 3 student with isolated, bounded per-session stream state.

The sampler is the training-native [1000, 250], with independent noise seeds
0 and 1. One latent produces four *new* RGB frames, without interpolation.
"""
from contextlib import nullcontext
from pathlib import Path
import time
import types
import os

import numpy as np
from PIL import Image, ImageOps
import torch

from .config import ROOT, path
CHECKPOINT = path('PARKOUR_CHECKPOINT', ROOT / 'models/parkour-release/stage3/dit_step500.safetensors')
VAE_PATH = path('PARKOUR_VAE_PATH', ROOT / 'models/parkour-release/shared/Wan2.2_VAE.pth')
TEXT_PATH = path('PARKOUR_TEXT_PATH', ROOT / 'models/parkour-release/shared/text_table.pt')
SCENE_PROMPT = 'First-person rooftop parkour gameplay. Follow the whitebox video camera, geometry and motion. Match the rendering style, surface materials, textures and lighting of the first RGB frame. Temporally consistent, detailed game graphics.'
PROFILES = {'fast': (448, 256), 'balanced': (672, 384), 'native': (832, 480)}


def fit_image(image, size):
    return ImageOps.fit(image.convert('RGB'), size, Image.Resampling.LANCZOS)


class VAEStream:
    """Feature caches live on this object, never on the shared VAE module."""
    def __init__(self, vae, device, dtype=torch.bfloat16):
        from wanvendor.vae2_2 import count_conv3d
        self.m, self.device, self.dtype = vae.model, device, dtype
        self.mean = vae.scale[0].view(1, -1, 1, 1, 1)
        self.inv_std = vae.scale[1].view(1, -1, 1, 1, 1)
        self.enc_map = [None] * count_conv3d(self.m.encoder)
        self.dec_map = [None] * count_conv3d(self.m.decoder)
        self.enc_first = self.dec_first = True

    def precision(self):
        return torch.autocast('cuda', dtype=self.dtype) if self.dtype != torch.float32 else nullcontext()

    def encode(self, frames):
        video = torch.from_numpy(np.array(frames, copy=True, order='C')).to(self.device)
        return self.encode_tensor(video)

    def encode_tensor(self, video):
        from wanvendor.vae2_2 import patchify
        video = video.permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1)
        with self.precision():
            x = patchify(video, patch_size=2)
            out, i = [], 0
            while i < x.shape[2]:
                step = 1 if self.enc_first else 4
                if i + step > x.shape[2]:
                    raise ValueError('VAE requires frame 0, then groups of four frames')
                out.append(self.m.encoder(x[:, :, i:i+step], feat_cache=self.enc_map, feat_idx=[0]))
                self.enc_first = False
                i += step
            mu = self.m.conv1(torch.cat(out, 2)).chunk(2, dim=1)[0]
        return (mu.float() - self.mean) * self.inv_std

    def decode(self, latent):
        from wanvendor.vae2_2 import unpatchify
        with self.precision():
            x = self.m.conv2((latent.float() / self.inv_std + self.mean).to(self.dtype))
            out = []
            for i in range(x.shape[2]):
                out.append(self.m.decoder(x[:, :, i:i+1], feat_cache=self.dec_map,
                                          feat_idx=[0], first_chunk=self.dec_first))
                self.dec_first = False
            video = unpatchify(torch.cat(out, 2), patch_size=2)
        return video.float().clamp_(-1, 1)


class GraphVAEStream(VAEStream):
    """Capture steady causal convolutions and their explicit feature-cache IO."""
    def __init__(self, *args, graph_cache, **kwargs):
        super().__init__(*args, **kwargs)
        self.graph_cache = graph_cache
        self.calls = {'encode': 0, 'decode': 0}

    def _run(self, kind, argument):
        function = super().encode_tensor if kind == 'encode' else super().decode
        self.calls[kind] += 1
        if self.calls[kind] <= 2:
            return function(argument)
        attribute = 'enc_map' if kind == 'encode' else 'dec_map'
        current = getattr(self, attribute)
        key = (kind, tuple(argument.shape), str(argument.dtype), str(self.device))
        if key not in self.graph_cache:
            static = argument.clone()
            inputs = [v.clone() if isinstance(v, torch.Tensor) else v for v in current]
            def reset():
                setattr(self, attribute, list(inputs))
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    reset()
                    function(static)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            reset()
            graph = torch.cuda.CUDAGraph()
            # Encoder/DiT/decoder run on independent worker threads. A capture
            # must not prohibit allocations or copies in the other stages.
            with torch.cuda.graph(graph, stream=stream, capture_error_mode='thread_local'):
                output = function(static)
            self.graph_cache[key] = dict(graph=graph, argument=static, inputs=inputs,
                output=output, cache=list(getattr(self, attribute)))
            setattr(self, attribute, current)
        record = self.graph_cache[key]
        record['argument'].copy_(argument)
        for target, source in zip(record['inputs'], current):
            if isinstance(target, torch.Tensor):
                target.copy_(source)
        record['graph'].replay()
        setattr(self, attribute, list(record['cache']))
        return record['output']

    def encode(self, frames):
        video = torch.from_numpy(np.array(frames, copy=True, order='C')).to(self.device)
        return self._run('encode', video)

    def decode(self, latent):
        return self._run('decode', latent)


def install_static_context(model, context):
    """Cache scene text projections and per-layer text K/V once (exact)."""
    from gamemaster.models.gamemaster_dit import sdpa
    embedded = model.text_embedding(context)
    for block in model.blocks:
        attn = block.cross_attn
        b, length, _ = embedded.shape
        k = attn.norm_k(attn.k(embedded)).view(b, length, attn.num_heads, attn.head_dim)
        v = attn.v(embedded).view(b, length, attn.num_heads, attn.head_dim)
        def forward(self, x, context, Fl, hw, keys=k, values=v):
            b, length, _ = x.shape
            q = self.norm_q(self.q(x)).view(b, length, self.num_heads, self.head_dim)
            return self.o(sdpa(q, keys, values).reshape(b, length, -1))
        attn.forward = types.MethodType(forward, attn)
    model.text_embedding.forward = lambda _: embedded
    # RoPE's plain tensors otherwise copy CPU -> GPU in every attention block.
    rope = model.rope
    for key in ('f_t', 'f_h', 'f_w'):
        setattr(rope, key, getattr(rope, key).to(context.device))
    grid = rope._grid_freqs
    cache = {}
    def cached_grid(self, Fl, Hl, Wl, device, f_start=0):
        key = Fl, Hl, Wl, f_start
        if key not in cache:
            cache[key] = grid(Fl, Hl, Wl, device, f_start)
        return cache[key]
    rope._grid_freqs = types.MethodType(cached_grid, rope)


def install_vae_fusion(vae_model):
    """Optional fused VAE norm + SiLU; convolution cache boundaries stay intact."""
    from wanvendor.vae2_2 import RMS_norm
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.accumulated_recompile_limit = 512
    def norm_silu(x, gamma, bias, scale):
        return torch.nn.functional.silu(torch.nn.functional.normalize(x, dim=1)*scale*gamma+bias)
    fused = torch.compile(norm_silu, fullgraph=True, dynamic=True)
    class Fused(torch.nn.Module):
        def __init__(self, norm):
            super().__init__()
            self.norm = norm
        def forward(self, x):
            return fused(x,self.norm.gamma,self.norm.bias,self.norm.scale)
    for seq in list(vae_model.modules()):
        if isinstance(seq, torch.nn.Sequential):
            for i in range(len(seq)-1):
                if isinstance(seq[i],RMS_norm) and isinstance(seq[i+1],torch.nn.SiLU):
                    seq[i],seq[i+1] = Fused(seq[i]),torch.nn.Identity()


class ResidentEngine:
    def __init__(self, device='cuda:0', vae_dtype=torch.bfloat16):
        from gamemaster.models.gamemaster_dit import GameMasterDiT, ti2v_5b_config
        from wancond.cond import attach_cond
        from wanvendor.vae2_2 import Wan2_2_VAE
        import safetensors.torch as st
        torch.set_num_threads(4)
        if os.getenv('WAN_CUDNN_BENCHMARK') == '1':
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.benchmark_limit = 8
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.vae_dtype = vae_dtype
        t0 = time.perf_counter()
        with torch.device('meta'):
            model = attach_cond(GameMasterDiT(**ti2v_5b_config(), causal=True, zero_init_head=False))
        model.load_state_dict(st.load_file(str(CHECKPOINT)), strict=True, assign=True)
        model.rope = type(model.rope)(model.dim // model.num_heads, max_pos=1024)
        self.model = model.to(self.device, torch.bfloat16).eval().requires_grad_(False)
        attach_cond(self.model)
        self.context = torch.load(TEXT_PATH, map_location='cpu', weights_only=True)['emb'][SCENE_PROMPT][None].to(self.device, torch.bfloat16)
        self.vae = Wan2_2_VAE(vae_pth=str(VAE_PATH), device=self.device)
        self.vae.model.eval().requires_grad_(False)
        if os.getenv('WAN_COMPILE_VAE_NORM') == '1':
            install_vae_fusion(self.vae.model)
        if os.getenv('WAN_VAE_BF16_WEIGHTS') == '1':
            self.vae.model.to(torch.bfloat16)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            install_static_context(self.model, self.context)
        self.load_seconds = time.perf_counter() - t0
        self.active = None
        self.ref_mix = float(os.getenv('PARKOUR_REF_MIX', '0'))

    def stream(self):
        return VAEStream(self.vae, self.device, self.vae_dtype)

    @torch.inference_mode()
    def start(self, first, condition, reference=None, profile='native', seed=0):
        if profile not in PROFILES:
            raise ValueError('Unknown resolution profile')
        size = PROFILES[profile]
        if self.active is not None:
            self.close()
        self.condition, self.output = self.stream(), self.stream()
        z0 = self.stream().encode(np.asarray(fit_image(first, size))[None]).to(torch.bfloat16)
        c0 = self.condition.encode(np.asarray(fit_image(condition, size))[None]).to(torch.bfloat16)
        # Parkour uses the full styled first frame as the immutable global reference.
        zr = z0  # Parkour was trained with the full RGB first frame as global reference.
        from wancond.ref import ref_cache
        from wancond.cond import cat_cond
        self.kv = self.model.init_kv_cache(kv_window=19, rope_cap=20, sink_size=1)
        self.zero = torch.zeros(1, device=self.device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ref_cache(self.model, self.kv, zr[:, None], self.context)
            self.kv['ref_all_visible'] = True
            self.model.forward_frame(cat_cond(z0, c0), self.zero, self.context, 0, self.kv, commit=True)
        self.noise = torch.Generator(device=self.device).manual_seed(seed)
        self.renoise = torch.Generator(device=self.device).manual_seed(seed + 1)
        self.shape, self.index, self.size = z0.shape, 1, size
        first_video = self.output.decode(z0)
        self.active = True
        return self.pixels(first_video)

    @staticmethod
    def pixels(video):
        return video[0].permute(1, 2, 3, 0).add(1).mul(127.5).clamp(0, 255).to(torch.uint8).contiguous().cpu().numpy()

    @torch.inference_mode()
    def push(self, frames):
        from wancond.cond import cat_cond
        if not self.active or len(frames) != 4:
            raise ValueError('Start a session and supply exactly four consecutive RGB frames')
        if frames.shape[1:3] != self.size[::-1]:
            raise ValueError('Condition resolution changed during the session')
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        ck = self.condition.encode(frames).to(torch.bfloat16)
        torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        x = self.denoise(ck)
        torch.cuda.synchronize(self.device)
        t2 = time.perf_counter()
        pixels = self.pixels(self.output.decode(x))
        torch.cuda.synchronize(self.device)
        t3 = time.perf_counter()
        self.index += 1
        return pixels, {'encode_ms': (t1-t0)*1000, 'dit_ms': (t2-t1)*1000,
                        'decode_ms': (t3-t2)*1000, 'total_ms': (t3-t0)*1000,
                        'model_fps': 4/(t3-t0), 'latent_index': self.index-1}

    def denoise(self, ck):
        from wancond.cond import cat_cond
        x = torch.randn(self.shape, device=self.device, generator=self.noise)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for step, level in enumerate((1000., 250.)):
                self.kv['ref_mix'] = self.ref_mix if step == 1 else 0.
                t = torch.full((1,), level, device=self.device)
                v = self.model.forward_frame(cat_cond(x.to(torch.bfloat16), ck), t,
                                            self.context, self.index, self.kv, commit=False).float()
                x = x - (level / 1000.) * v
                if step == 0:
                    fresh = torch.randn(x.shape, device=self.device, generator=self.renoise)
                    x = 0.75 * x + 0.25 * fresh
            self.kv['ref_mix'] = 0.
            self.model.forward_frame(cat_cond(x.to(torch.bfloat16), ck), self.zero,
                                     self.context, self.index, self.kv, commit=True)
        return x

    def close(self):
        self.active = None
        self.graph_state = None
        for key in ('kv', 'condition', 'output'):
            if hasattr(self, key):
                delattr(self, key)


class GraphEngine(ResidentEngine):
    """Capture the native two denoise passes and clean commit at a full window.

    Persistent inputs hold RAW history K/V, with exactly the original sink and
    eviction order. Fresh RNG tensors are produced outside capture on every call.
    No frame reuse, interpolation, quantization or denoise-pass skipping.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.graph_state = None
        self.graph_cache = {}
        self.graph_banks = {}
        self.graph_pool = None
        self.early_profiles = {PROFILES['fast']}
        self.graph_enabled = os.getenv('PARKOUR_CUDA_GRAPH', '1') == '1'

    def _graph_pass(self, ck, noise, renoise):
        from wancond.cond import cat_cond
        x = noise
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for step, level in enumerate((1000., 250.)):
                self.kv['ref_mix'] = self.ref_mix if step == 1 else 0.
                t = torch.full((1,), level, device=self.device)
                v = self.model.forward_frame(cat_cond(x.to(torch.bfloat16), ck), t,
                    self.context, min(self.index, 20), self.kv, commit=False).float()
                x = x - (level / 1000.) * v
                if step == 0:
                    x = .75*x + .25*renoise
            self.kv['ref_mix'] = 0.
            self.model.forward_frame(cat_cond(x.to(torch.bfloat16), ck), self.zero,
                self.context, min(self.index, 20), self.kv, commit=True)
        return x

    def _capture(self, ck):
        original = self.kv
        # Only one model worker runs at a time. All history-length graphs at a
        # resolution can therefore read views of ONE full-window input bank.
        # This avoids keeping 1+2+...+20 separate copies of historical K/V.
        bank_key = tuple(ck.shape)
        if bank_key not in self.graph_banks:
            tokens = 20*(ck.shape[-2]//2)*(ck.shape[-1]//2)
            def full(t):
                return torch.empty((t.shape[0], tokens, *t.shape[2:]), device=t.device, dtype=t.dtype)
            self.graph_banks[bank_key] = dict(k=[full(v) for v in original['k']],
                v=[full(v) for v in original['v']], ref_k=[v.clone() for v in original['ref_k']],
                ref_v=[v.clone() for v in original['ref_v']], ck=ck.clone(),
                noise=torch.zeros(self.shape, device=self.device),
                renoise=torch.zeros(self.shape, device=self.device))
        bank = self.graph_banks[bank_key]
        length = original['k'][0].shape[1]
        keys = [v[:, :length] for v in bank['k']]
        values = [v[:, :length] for v in bank['v']]
        ref_k, ref_v = bank['ref_k'], bank['ref_v']
        condition, noise, renoise = bank['ck'], bank['noise'], bank['renoise']
        for target, source in zip(keys+values+ref_k+ref_v,
                                  original['k']+original['v']+original['ref_k']+original['ref_v']):
            target.copy_(source)
        condition.copy_(ck)
        def reset():
            self.kv = dict(original, k=list(keys), v=list(values),
                           ref_k=ref_k, ref_v=ref_v,
                           fidx=[list(f) for f in original['fidx']])
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                reset()
                self._graph_pass(condition, noise, renoise)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, pool=self.graph_pool,
                              capture_error_mode='thread_local'):
            output = self._graph_pass(condition, noise, renoise)
        output_k, output_v = self.kv['k'], self.kv['v']
        self.kv = original
        self.graph_state = dict(graph=graph, ck=condition, noise=noise, renoise=renoise,
            output=output, keys=keys, values=values, output_k=output_k, output_v=output_v)
        self.graph_state.update(ref_k=ref_k, ref_v=ref_v)

    def denoise(self, ck):
        if not self.graph_enabled or (self.index < 20 and self.size not in self.early_profiles):
            return super().denoise(ck)
        key = (self.size, min(self.index, 20))
        fresh = key not in self.graph_cache
        if fresh:
            self._capture(ck)
            self.graph_cache[key] = self.graph_state
        s = self.graph_cache[key]
        self.graph_state = s
        s['ck'].copy_(ck)
        s['noise'].copy_(torch.randn(self.shape, device=self.device, generator=self.noise))
        s['renoise'].copy_(torch.randn(self.shape, device=self.device, generator=self.renoise))
        # Copying before replay also permits resuming the original eager sampler.
        if not fresh:
            for target, source in zip(s['keys']+s['values'], self.kv['k']+self.kv['v']):
                target.copy_(source)
        for target, source in zip(s['ref_k']+s['ref_v'], self.kv['ref_k']+self.kv['ref_v']):
            target.copy_(source)
        s['graph'].replay()
        self.kv['k'], self.kv['v'] = s['output_k'], s['output_v']
        for frames in self.kv['fidx']:
            frames.append(self.index)
            if len(frames) > 20:
                del frames[1]
        return s['output']


class PipelineEngine(GraphEngine):
    """Independent causal VAE streams on two GPUs around the resident DiT.

    Each stage is driven by its own serial worker. Latents are small peer copies;
    decoded frames and condition frames never need to traverse the network twice.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.graph_pool = torch.cuda.graph_pool_handle()
        self.early_profiles = {PROFILES['native']}
        from wanvendor.vae2_2 import Wan2_2_VAE
        self.encode_device = torch.device(os.getenv('PARKOUR_ENCODE_DEVICE', 'cuda:1'))
        self.decode_device = torch.device(os.getenv('PARKOUR_DECODE_DEVICE', 'cuda:2'))
        self.encode_vae = Wan2_2_VAE(vae_pth=str(VAE_PATH), device=self.encode_device)
        self.decode_vae = Wan2_2_VAE(vae_pth=str(VAE_PATH), device=self.decode_device)
        for vae in (self.encode_vae, self.decode_vae):
            vae.model.eval().requires_grad_(False)
            if os.getenv('WAN_COMPILE_VAE_NORM') == '1':
                install_vae_fusion(vae.model)
        self.vae_graph_cache = {}
        del self.vae  # All VAE computation now uses the two stage-specific copies.

    @torch.inference_mode()
    def start(self, first, condition, reference=None, profile='native', seed=0):
        from wancond.ref import ref_cache
        from wancond.cond import cat_cond
        if profile not in PROFILES:
            raise ValueError('Unknown resolution profile')
        self.close()
        torch.cuda.set_device(self.device)
        size = PROFILES[profile]
        self.condition = GraphVAEStream(self.encode_vae, self.encode_device, self.vae_dtype,
                                        graph_cache=self.vae_graph_cache)
        self.output = GraphVAEStream(self.decode_vae, self.decode_device, self.vae_dtype,
                                    graph_cache=self.vae_graph_cache)
        first_encoder = VAEStream(self.encode_vae, self.encode_device, self.vae_dtype)
        z0 = first_encoder.encode(np.asarray(fit_image(first, size))[None]).to(self.device, torch.bfloat16)
        c0 = self.condition.encode(np.asarray(fit_image(condition, size))[None]).to(self.device, torch.bfloat16)
        self.kv = self.model.init_kv_cache(kv_window=19, rope_cap=20, sink_size=1)
        self.zero = torch.zeros(1, device=self.device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ref_cache(self.model, self.kv, z0[:, None], self.context)
            self.kv['ref_all_visible'] = True
            self.model.forward_frame(cat_cond(z0, c0), self.zero, self.context, 0, self.kv, commit=True)
        self.noise = torch.Generator(device=self.device).manual_seed(seed)
        self.renoise = torch.Generator(device=self.device).manual_seed(seed+1)
        self.shape, self.index, self.size = z0.shape, 1, size
        pixels = self.pixels(self.output.decode(z0.to(self.decode_device)))
        self.active = True
        return pixels

    @torch.inference_mode()
    def encode_step(self, frames):
        torch.cuda.set_device(self.encode_device)
        if not self.active or len(frames) != 4 or frames.shape[1:3] != self.size[::-1]:
            raise ValueError('Expected four ordered condition frames at the session resolution')
        t0 = time.perf_counter()
        ck = self.condition.encode(frames).to(self.device, torch.bfloat16)
        torch.cuda.synchronize(self.encode_device)
        return ck, (time.perf_counter()-t0)*1000

    @torch.inference_mode()
    def model_step(self, ck):
        torch.cuda.set_device(self.device)
        t0 = time.perf_counter()
        x = self.denoise(ck)
        # Own storage on the decode device before the next graph overwrites x.
        result = x.to(self.decode_device)
        torch.cuda.synchronize(self.device)
        index = self.index
        self.index += 1
        return result, (time.perf_counter()-t0)*1000, index

    @torch.inference_mode()
    def decode_step(self, x):
        torch.cuda.set_device(self.decode_device)
        t0 = time.perf_counter()
        pixels = self.pixels(self.output.decode(x))
        torch.cuda.synchronize(self.decode_device)
        return pixels, (time.perf_counter()-t0)*1000

    @torch.inference_mode()
    def push(self, frames):
        ck, encode_ms = self.encode_step(frames)
        x, dit_ms, index = self.model_step(ck)
        pixels, decode_ms = self.decode_step(x)
        ms = encode_ms+dit_ms+decode_ms
        return pixels, dict(encode_ms=encode_ms, dit_ms=dit_ms, decode_ms=decode_ms,
                           total_ms=ms, model_fps=4000/ms, latent_index=index)
