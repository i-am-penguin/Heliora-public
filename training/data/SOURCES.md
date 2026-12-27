# Heliora multi-source driving data

The unified loader lives in `training/data/sources.yaml` plus per-source adapters.
Every adapter emits the same `UnifiedSample` (`new_img [2,6,128,256]`, `plan [33,15]`, `action [2]`).

Fine-tunes still start from comma's stock `driving_supercombo.onnx`. This file only
changes **which public clips** can feed that fine-tune.

## Deployed-weight rule

Sources with `deploy_ok: false` (Waymo, nuScenes/nuPlan, Argoverse 2, Lyft, ONCE,
KITTI/KITTI-360, Cityscapes, Mapillary, BDD100K, PhysicalAI-AV, OpenDV-YouTube)
stay in the research loader. The default unified iterator drops them so shipped
comma-four weights are not trained on non-commercial or YouTube-ToS data.

## Access notes

- **BDD100K:** the official `bdd-data.berkeley.edu` portal is dead. Use the ETH mirror
  `https://dl.cv.ethz.ch/bdd100k/data/`, Hugging Face copies (`dronefreak/BDD100K`,
  `ShantyCam/bdd100k-det`), Kaggle, or set `BDD100K_ROOT` to a local extract.
- **nuScenes:** the owner already has a Motional account. Downloads run on his PC.
  Point the adapter at that tree with `NUSCENES_ROOT=/path/to/nuscenes` or
  `--local-path nuscenes=/path/to/nuscenes`. Expected layout: `v1.0-mini` or
  `v1.0-trainval` plus `samples/CAM_FRONT`.
- **Hugging Face:** automated signup is blocked. Loaders read optional `HF_TOKEN`
  (or `HUGGING_FACE_HUB_TOKEN`) for gated repos such as PhysicalAI-AV. Without a
  token they fall back to ungated sources (comma, KITTI AWS, Argoverse S3, HF/ETH
  BDD mirrors, OpenDV CSV).
- **Kaggle:** account `heliorauae27` exists. The key stays on Heliora's box, not in
  this repo. Loaders read `KAGGLE_USERNAME`/`KAGGLE_KEY` or `~/.kaggle/kaggle.json`.
  Mirrors: `solesensei/solesensei_bdd100k`, `marquis03/bdd100k`,
  `a7madmostafa/bdd100k-yolo`, `philculliton/lyft-full-training-set`.
- **TeslaCam:** `training.teslacam.ingest.prepare_teslacam` writes comma2k19-style
  segments. Set `TESLACAM_DIR` to the USB folder.

## Owner signup list

- NVIDIA PhysicalAI-AV — existing HF account + NVIDIA AV Dataset License + optional `HF_TOKEN`
- Waymo Open Perception + Motion — Google account at waymo.com/open
- nuScenes and nuPlan — Motional account already exists; local path on the owner's PC
- Lyft / Woven Level 5 — woven.toyota prediction dataset form
- KITTI-360 — cvlibs account
- Cityscapes — cityscapes-dataset.com (manual approval)
- Mapillary Vistas — Mapillary login

No login: comma2k19, commaCarSegments, commaVQ, Argoverse 2 (S3), KITTI (AWS),
BDD100K mirrors, ONCE (Google Drive/Baidu), OpenDV metadata CSV, CARLA/MetaDrive generators.

## Sampling

`training.data.unified.iter_unified_samples` up-weights hard braking, strong lateral
accel, highway speed, and Middle-East region tags. comma2k19 itself is California
I-280 (right-hand highway) and has no UAE clips. OpenDV metadata currently lists
7 UAE and 4 Egypt videos; those stay research-only because of YouTube ToS.
