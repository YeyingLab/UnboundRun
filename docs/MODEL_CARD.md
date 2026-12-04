# UnboundRun model interface

## Model

The supported renderer adapts Wan2.2-TI2V-5B for whitebox-conditioned video generation. RGB and whitebox latents use separate patch projections whose outputs are summed. A first RGB image supplies the initial latent and appearance reference. A fixed scene prompt describes the rendering task.

The causal student uses two noise levels, 1000 and 250, with re-noising between passes. A further clean commit forward computes KV used by subsequent blocks. Each new latent decodes four new frames. No frame interpolation is part of this sampler.

## Checkpoints

Use the final Stage 3 student and fixed text table from the [UnboundRun model repository](https://huggingface.co/YeyingLab/UnboundRun). The byte-identical shared VAE is available from the [official Wan repository](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/blob/921dbaf3f1674a56f47e83fb80a34bac8a8f203e/Wan2.2_VAE.pth). Follow the [Quick start](../README.md#quick-start) for download and verification commands.

Upstream model licenses apply independently of the code license.

## Training interface

Input examples contain whitebox video, the first RGB frame and text. Full RGB clips are supervision targets. The staged training entry points follow whitebox adaptation, causal teacher training, consistency distillation and self-forcing DMD. The bundled data adapter targets the existing Parkour paired-TAR schema; see the dataset's own release for collection size, composition and permitted use.

## Intended use and limits

The system is intended for research on structurally controlled generative rendering and interactive parkour. Geometry and game state are engine-managed. Generated appearance can drift or conflict with structure, particularly after long histories or large view changes. Visibility memory retrieves static-surface appearances; it does not persist a fully textured 3D scene or guarantee indefinite recall at bounded storage.

Hardware, backend, resolution and memory length affect resource use. The software's fixed active attention budget is distinct from its growing history bank. No performance, safety-critical control or physical-simulation guarantee is made by this source package.
