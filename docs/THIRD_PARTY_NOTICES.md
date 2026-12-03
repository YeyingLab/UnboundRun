# Third-party notices and source provenance

UnboundRun-owned source is Apache-2.0. The project owner has authorized publication of the procedural `pk` generator and the Unreal capture implementation under that license.

| Component | Provenance and terms |
|---|---|
| `wanvendor/` | Alibaba Wan Team VAE, T5 and tokenizer implementations. Original copyright headers are retained. See the included Apache-2.0 text and the upstream Wan project; model weights keep their own terms. |
| `gamemaster/models/gamemaster_dit.py` | Shared project implementation with DiffSynth-Studio and causal-model design provenance documented in its header. Original source structure/parameter names are retained for compatibility. Apache-2.0 text is included in `licenses/`. |
| `stage2_cd/`, `stage3_dmd/` | Shared consistency-distillation and self-forcing/DMD implementations. The consistency-distillation adaptation follows [thu-ml/Causal-Forcing](https://github.com/thu-ml/Causal-Forcing), Apache-2.0; provenance is retained in the source headers. |
| `web_demo/frontend/vendor/three.*.js` | Three.js, MIT. The full upstream notice is retained next to the files and in `licenses/Three.js-MIT.txt`. |
| `third_party/parkour/pk/` | Author-provided procedural generator, rig, dynamics and whitebox renderer. The optional structured-plan extension preserves the native random-generation interface. |
| `data_pipeline/unreal/` | Author-provided capture/material code and portable plugin/launch wrappers. Unreal Engine, Manny/Quinn, template animations and externally obtained scene/material binaries are not included and retain their own terms. |

The code license does not relicense external Wan/Qwen model weights or downloaded training datasets. Dependency packages retain their respective licenses.

Upstream implementation references include [Wan2.2](https://github.com/Wan-Video/Wan2.2) and [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio). References to Incantation in the shared transformer header describe its design provenance; the historical upstream repository is not vendored here.

[Source provenance](../release/source-manifest.json) records original file hashes under their current paths. The [file manifest](../release/file-manifest.json) records the packaged files. Neither contains local credentials or private machine paths.
