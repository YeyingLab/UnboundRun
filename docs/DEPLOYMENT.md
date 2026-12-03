# Browser deployment

Run `python scripts/serve.py --whitebox-only` first. The default listener is local HTTP at `127.0.0.1:8005`; add `--host 0.0.0.0` only when intentionally exposing the service. Use your own HTTPS reverse proxy for remote browsers and preserve WebSocket upgrades.

## Neural demo

1. Download the final student, VAE and fixed text table.
2. Copy `configs/single_gpu.env.example` to `.env` and set the EGL/CUDA devices.
3. Start `python scripts/serve.py`.
4. Open the page, wait for the model to become ready, provide a style frame, then start autoplay or manual play.

`PARKOUR_MEMORY=reference` enables live geometry-guided memory. Engine poses are rendered server-side together with depth, normal and semantic buffers. For binary image-only clients, use `PARKOUR_MEMORY=fifo19`; image streams alone have no geometry.

The interface retains its original Chinese labels. Main labels: 自动演示 = autoplay; 手动挑战 = manual challenge; 启用世界模型 = enable neural rendering; 对话造地图 = course agent; 开始跑酷 = start. **W** jumps/vaults, **S** slides, **A/D** changes lanes, drag changes the view, and **R** retries.

## Three-GPU configuration

Copy `configs/three_gpu.env.example` to `.env`. Its CUDA-visible order is DiT / condition encoder / RGB decoder. The template selects `cached` memory and native 832×480 output. Install `requirements/memory.txt`. EGL selection is independent of CUDA remapping; discover indices using `python -m unboundrun.egl`.

Geometry is rendered at half output resolution rather than downsampled from the color buffers. DiT histories, graph inputs and style-reference pointers are reset between sessions. The active history is bounded, but full memory storage grows; see [MEMORY.md](MEMORY.md).

The optimized memory policies reserve 32 raw-KV GPU slots by default. Set `PARKOUR_MEMORY_GPU_SLOTS` to an integer of at least 20 to change that budget. Older entries remain available in CPU RAM. Plan host memory for session length and allow for CPU-to-GPU transfers during retrieval.

## EGL rendering

The configuration templates use `PARKOUR_EGL_SOFTWARE=1` (Mesa software EGL) to avoid sharing a graphics context with CUDA inference. Install Mesa EGL/DRI packages for this mode. Software rendering can limit throughput. For hardware rendering, set `PARKOUR_EGL_SOFTWARE=0` and assign `PARKOUR_RENDER_GPU` to a dedicated EGL device that is not running the DiT, VAE or other workloads. A graphics/compute driver fault on a shared GPU can affect inference even when the renderer runs in another process.

EGL runs in an owned child process. `PARKOUR_EGL_TIMEOUT=30` limits a render wait; a crash or timeout stops that worker. `PARKOUR_EGL_FALLBACK=1` retries the block once using software EGL and keeps that backend for subsequent requests. Set it to 0 to report the failure instead. Course data compiled by the controller is sent only when the worker needs it, including after a restart.

`/api/status` reports the actual `whitebox_render` (`server_gpu` or `server_software`), process, GL renderer and fallback reason in `whitebox_backend`. The browser labels software rendering as CPU whitebox; recordings include the final backend. Encoder, DiT and decoder CUDA Graph captures use thread-local error checks so allocations in another pipeline worker do not invalidate a capture.

## Optional workers

An uploaded style image avoids any image-generation dependency. To generate one locally, create a separate environment using `requirements/image.txt`, set `QWEN_MODEL_PATH`, and run `python scripts/serve.py --qwen`. This worker listens locally on port 17861.

For the course agent, follow [AGENT.md](AGENT.md). Its local worker uses port 17862. Do not load auxiliary models onto a device without sufficient available memory.

## Operations

`deploy/*.service.example` contains optional systemd templates. Change the installation directory and account for your machine. No production domain, certificate, private configuration or remote credentials are supplied. Generated videos and session records go to ignored `artifacts/` directories. One neural session occupies the renderer at a time.

Browser telemetry is diagnostic. It distinguishes model stage capacity from output/display throughput; it is not a control-to-display latency guarantee. The source release does not include paper timing experiments.
