# Data and geometry formats

The loader accepts the paired TAR format used by GameCrafter-Parkour-v3 and the UnboundRun capture pipeline. Dataset and model storage are separate from the source repository.

To download a compatible collection from Hugging Face, install `requirements/data.txt` and run `python scripts/download_data.py --repo-id OWNER/DATASET --out data/GameCrafter-Parkour-v3`. Choose the published repository explicitly; no full UnboundRun-Pairs download location is assumed by this source release. Use `--revision` to pin a dataset version and repeated `--include` globs to select files. Authenticated access uses the standard Hugging Face login or `HF_TOKEN` environment variable.

```text
DATASET_ROOT/
  data/SCENE/RUN/
    frames-000000.tar
    frames-001600.tar
    index/
      meta.json
      frames.jsonl
      episodes.npy
      clips_81.json
      episodes/ep_000.json
```

Each TAR contains up to 1600 frame numbers. Entries are `000000.jpg` (Unreal RGB), `000000.whitebox.jpg` (Python whitebox), `000000.ids.png` (Unreal semantic IDs), and `000000.json` (camera/time/body metadata). The simulation runs at 48 Hz and capture normally samples every third step, giving 16 FPS. Source frames are 1280×704; the training adapter applies matching crops/resizes to both streams at 832×480.

`clips_81.json` stores `start`, exclusive `end`, and `episode`. Every training clip contains 81 frames and stays within one episode. Dataset splitting is performed by complete run. Episode logs specify primitive geometry, motion segments, joints, cameras and dynamics; camera/body units are centimeters and degrees, with UE axes and Z up.

## Runtime geometry NPZ

| Key | Shape | Meaning |
|---|---|---|
| `depth` | `[T,Hg,Wg]` | Positive camera-forward distance in centimeters; sky is zero |
| `normals` | `[T,Hg,Wg,3]` | World-space unit surface normals |
| `ids` | `[T,Hg,Wg]` | Integer semantic categories |
| `cams` | `[T,7]` | x, y, z, pitch, yaw, roll, horizontal FOV after canvas cropping |

At native output size, geometry is rendered at 416×240 and pools to a 15×26 token grid. It is not normalized device depth. RGB, whitebox and geometry row `t` must describe the same scene time and viewpoint. Index 0 initializes the session; rows 1–4 accompany the first newly generated latent.

Semantic classes: 0 sky, 1 ground, 2 roof, 3 building, 6 obstacle, 7 coin, 8 falling rock/debris, 10 player. Visibility retrieval uses classes 1/2/3/6 according to the current implementation. Coins, rocks and the player are excluded from geometric historical retrieval.

The bundled example is a small input clip, not the full training collection or a paper benchmark. Its geometry is raw engine output. Compressed NPZ storage is lossless; load with `numpy.load(..., allow_pickle=False)`.
