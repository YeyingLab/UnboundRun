# Unreal capture source

The original capture actor was authored against **UE 5.8**. The release wraps it in `UnboundRunCapture`, a standalone runtime plugin. It removes the old application's fighter dependency and supplies a dedicated capture game mode. The plugin wrapper has not been built in this Linux environment.

## Project setup

1. Create a dedicated C++ Third Person project in your installed UE version, with the Manny/Quinn template assets.
2. Copy `UnboundRunCapture/` into the project's `Plugins/` directory, enable it and generate/build project files.
3. Set the map's default game mode to `UnboundRunCaptureGameMode`.
4. Enable the Python Editor Script Plugin and run `materials/bootstrap_materials.py` in the editor. This creates the required whitebox, basic surface and semantic postprocess materials.
5. Set custom depth-stencil rendering to **Enabled with Stencil** in project settings. The capture also requests `r.CustomDepth=3`.
6. Generate episode JSONs using `data_pipeline/generate_episode.py`, then launch `capture.ps1` with explicit editor, project, episode and output paths.

The capture expects the template skeletal meshes:

```text
/Game/Characters/Mannequins/Meshes/SKM_Manny_Simple
/Game/Characters/Mannequins/Meshes/SKM_Quinn_Simple
```

Optional finger animation/material references follow the original Third Person template. No Epic template assets or engine binaries are contained in this repository. The capture actor poses the character from the recorded joint table rather than replaying the reference animation as the movement source.

## Materials and appearances

The bootstrap is a minimal pairing setup with simple colors. For production PBR materials, run `materials/make_parkour_material_v3.py` inside the editor after importing your own scene textures and preparing CC0 maps. Set:

- `UNBOUNDRUN_SCENE`: the scene identifier, for example `01_Sunlit_Mediterranean_Courtyard`.
- `UNBOUNDRUN_TEXTURE_DIR`: texture root containing `cc0_manifest.json` and asset subdirectories with color/normal/roughness/AO maps.
- `UNBOUNDRUN_MATERIAL_CACHE`: optional writable working directory; defaults to the project's `Saved/UnboundRunMaterials`.

`cc0_textures.json` is a source list, not a bundled texture pack. The full original scene library must be obtained separately. `parkour_materials.json` is written under the UE project's `Content/Generated/Parkour/` and consumed by the actor.

## Capture and postprocessing

The launcher accepts a map path and explicit machine-specific paths; it contains no original server paths. `-ParkourCapture` enables the capture game mode. Default source output is 1280×704 at 16 FPS, from a 48 Hz simulation with stride 3.

Copy the capture and episode directories to the processing host. Run the Python whitebox replay, optional semantic alignment check, paired-file check and TAR packer as documented in [DATA_PIPELINE.md](../../docs/DATA_PIPELINE.md).

Before large-scale collection, build the plugin and inspect one short paired capture in your actual UE version. Changes to engine rendering APIs or template asset paths may require adaptation. Data quality checks in this release do not stand in for a successful Unreal build.
