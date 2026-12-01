# Inference

Run commands from the checkout root. Install the base dependencies, copy `.env.example` to `.env`, and download Stage 3 plus the shared VAE/text table as described in the root README.

## Inputs

1. A whitebox video, normally 832×480.
2. An RGB style image matching its first viewpoint approximately.
3. For visibility memory, an NPZ containing `depth`, `ids`, `normals` and `cams` for the same input frames.

The first video frame initializes the structural VAE state. The style frame supplies the initial RGB latent and global appearance reference. Subsequent blocks each contain four whitebox frames; use **1 + 4K frames**, such as 81. The output preserves the input frame rate; the command does not resample time.

```bash
python scripts/infer.py --whitebox examples/rooftop/whitebox.mp4 \
  --style examples/rooftop/style.png --geometry examples/rooftop/geometry.npz \
  --memory reference --device cuda:0 --output outputs/example.mp4
```

Use `--check-inputs` to decode and validate the input contract without loading weights or using CUDA. `--max-blocks 2` limits a generation session. `--checkpoint`, `--vae` and `--text` override the root configuration.

## Memory modes

| Mode | Purpose | Dependencies |
|---|---|---|
| `fifo19` | Rolling history for image-only input | Base environment |
| `reference` | Readable reference implementation of visibility-guided memory | Base environment, geometry |
| `fast` | Fused visibility and direct raw-KV assembly | CUDA/Triton, native profile, geometry |
| `cached` | Fused memory with cached historical RoPE and dense masked SDPA | CUDA/Triton, native profile, geometry |

The public cached preset uses the dense attention path. It preserves the memory policy and number of model passes. Internal variable-length FlashAttention code is not selected by the public presets.

For `fast` and `cached`, `PARKOUR_MEMORY_GPU_SLOTS` sets a fixed raw-KV GPU cache (default 32, minimum 20); older KV is archived losslessly in CPU RAM and restored on retrieval. CPU history and GPU geometry still grow with the session. See [Memory](MEMORY.md#storage) for the storage and transfer costs.

`--profile fast` selects 448×256 and is available with `reference` or `fifo19`. Geometry must then be rendered at 224×128. Changing only the geometry image size without adjusting camera intrinsics is invalid.

## Geometry contract

See [DATA_FORMAT.md](DATA_FORMAT.md). Geometry must come from the engine, with depth in centimeters and camera-forward distance, world-space unit normals, semantic IDs, and cameras after the whitebox canvas crop. It must not be constructed from future generated RGB.

The adapter consumes only the current four geometry frames and committed past supports. Loading an NPZ in advance does not make future rows accessible to the memory policy.

## Generate new structural input

```bash
python scripts/generate_whitebox.py --output outputs/new_course \
  --seed 1102 --style mediterranean --frames 81 --software-egl
```

Omit `--software-egl` to use the configured hardware EGL device. Add `--style-frame your_style.png` to attach a style image. Otherwise the example uses the first whitebox frame as a simple grayscale style condition. `--episode` and `--start-step` replay an existing procedural episode. The command produces a video, raw geometry and a small metadata JSON; it does not require Unreal or a neural model.
