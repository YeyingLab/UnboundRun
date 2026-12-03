# Four-stage renderer training

Training consumes paired whitebox/RGB clips and their initial RGB frame. Logged actions, semantics and later RGB frames are not additional appearance conditions.

Install `requirements/training.txt`. Obtain the official Wan2.2-TI2V-5B assets separately: the diffusion checkpoint shards/index, `Wan2.2_VAE.pth`, UMT5 weights and tokenizer. Set `WAN_CHECKPOINT` to that directory. Obtain paired TAR data in the format described in [DATA_FORMAT.md](DATA_FORMAT.md).

```bash
export PARKOUR_DATA=/path/to/GameCrafter-Parkour-v3
export WAN_CHECKPOINT=/path/to/Wan2.2-TI2V-5B
export WAN_PYTHON="$PWD/.venv/bin/python"
export PARKOUR_GPUS=0,1,2,3
bash scripts/run_parkour.sh prepare
bash scripts/run_parkour.sh text
bash scripts/run_parkour.sh precompute
bash scripts/run_parkour.sh verify
```

Samples contain 81 frames at 16 FPS, resized/cropped identically to 832×480 in both streams. The first RGB frame is the style condition. Clips remain within episodes; splitting is by complete run. Precomputation reads original JPEGs from TAR rather than recompressing through video files.

| Stage | Operation | Default steps | Initialization |
|---|---|---:|---|
| 0 | Whitebox-conditioned bidirectional adaptation | 10,000 | Official Wan backbone |
| 1 | Causal teacher forcing | 6,000 | Stage 0 student |
| 2 | Causal consistency distillation | 12,000 | Stage 1 student |
| 3 | Self-forcing distribution matching | 500 | Student: Stage 2 EMA; teacher/critic: Stage 0 |

Run the staged orchestrator:

```bash
python scripts/parkour_pipeline.py --data-root "$PARKOUR_DATA" \
  --checkpoint "$WAN_CHECKPOINT" --gpus "$PARKOUR_GPUS"
```

It checks a small real encoding/forward/backward/checkpoint handoff before full training. It records a training plan and completion metadata. Use a fresh run/cache directory when changing inputs or settings.

Individual stages can be launched with `bash scripts/run_parkour.sh train0` through `train3`. Set `PARKOUR_RUN` to the desired stage directory. Stage 1/2 take `--init`; Stage 3 takes `--student_ckpt` and `--teacher_ckpt`. Consult each entry point's `--help` for optimization settings.

For a lightweight software check, the Parkour entry points accept `--dry_run`, which uses a tiny transformer. This tests code paths, not training quality. Validation utilities retained internally serve training and input contracts; paper benchmarks and ablations are not included.

Run an individual stage as `python -m unboundrun.training.stage0` through `python -m unboundrun.training.stage3`. Data preparation, latent precomputation, and cache verification are in `unboundrun.training.prepare_data`, `unboundrun.training.precompute`, and `unboundrun.training.verify_cache`. The launcher selects the FSDP presets in [configs/training](../configs/training).
