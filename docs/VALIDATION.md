# Software validation

These checks validate installation, interfaces and software behavior. The source release intentionally excludes paper benchmarks, baseline comparison runners and ablation experiments.

## CPU checks

Install `requirements/dev.txt` (including the dependencies for tiny training checks), then run from the checkout root:

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s parkour_demo/tests -v
node --test parkour_demo/tests/test_play_feedback.mjs
python scripts/infer.py --whitebox examples/rooftop/whitebox.mp4 \
  --style examples/rooftop/style.png --geometry examples/rooftop/geometry.npz --check-inputs
```

GPU kernel checks skip when CUDA is unavailable. Software EGL checks skip if no Mesa software device is installed. `python -m unboundrun.egl` lists devices without allocating CUDA model memory.

The tests exercise TAR loading and splits, training-stage handoffs, the first-frame conditioning contract, streaming reference attention, input transports, visibility selection, memory lifecycle and deterministic course compilation. They do not establish the speed or perceptual quality of a trained model.

Deployment regressions cover exact KV restoration across more than 600 committed entries with fixed device-slot storage, per-block pipeline metrics, renderer crashes/timeouts, backend fallback and process cleanup. A software EGL process check compares raw depth/semantic output with the native geometry contract. CUDA tests additionally check gathering restored KV slots through the fused kernels when an allocated device is available.

## Optional hardware checks

On an allocated CUDA device, run the same memory test modules without hiding CUDA. Then generate a short video using the bundled input and your downloaded final checkpoint. Test the browser separately with your intended EGL and encoder/decoder device mapping. Do not infer end-to-end browser speed from a model-only timing field.

The original capture actor is supplied as Unreal source. Its standalone plugin packaging requires a separate Windows/UE build validation. Model quality training and full GPU browser sessions are not automatically launched during packaging.

The [release validation record](../release/validation.json) documents the checks performed during the initial source packaging and deployment fixes. It uses the entry point names from those releases.
