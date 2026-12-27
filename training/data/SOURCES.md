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

## Owner signup list

Create free accounts / accept terms for:

- NVIDIA PhysicalAI-AV — Hugging Face account + NVIDIA AV Dataset License + `HF_TOKEN`
- Waymo Open Perception + Motion — Google account at waymo.com/open
- nuScenes and nuPlan — Motional account at nuscenes.org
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
