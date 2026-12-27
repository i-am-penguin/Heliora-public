# Heliora side-camera fusion report

Branch: `cloud/side-fusion` (from `feature/multicam`)

Tesla HW4 repeater, pillar, rear, and front-wide cameras produce tracks that planning can use. Detection stays on the tap-box. Comma consumes tracks, fuses them behind Params, and falls back to stock comma + Tesla CAN BSM whenever the feed is off, missing, or stale. Panda safety limits are unchanged.

This revision adds a real-image evaluation, an owner TeslaCam pseudo-label pipeline, and a retrained detector that mixes domain-randomised renders with COCO so the model does not forget real photographs.

## Models and licences

| Artifact | Role | Licence |
|---|---|---|
| YOLOX-Nano architecture + official `yolox_nano.onnx` / `.pth` (Megvii 0.1.1rc0) | Compact detector, 0.91 M params, 416×416, 1.08 GFLOPs | Apache-2.0 |
| COCO 2017 | Pretrain + licensed mix-in / official val eval | Annotations CC BY 4.0 |
| `heliora_yolox_nano.onnx` | Deployed fine-tune: randomised Tesla-rig renders + COCO train subset | Apache-2.0 weights + Heliora fine-tune |
| OWLv2 base (`google/owlv2-base-patch16-ensemble`) | Open-vocabulary teacher for eval labels and owner TeslaCam pseudo-labels | Apache-2.0 |
| Public Tesla FSD drive clips (`cfahlgren1/tesla-fsd-drive-5min`) | Real side/rear **evaluation only** | CC BY 4.0; **not** used to train deployed weights |
| Heliora tracker, calibration, fusion, renderer | Original fork code | MIT (openpilot / Heliora) |
| Ultralytics YOLOv8/v11 | **Not used** | AGPL-3.0, excluded |

Public multi-camera sets such as nuScenes, Waymo, and WoodScape were not used for training. WoodScape data is proprietary. The owner's TeslaCam USB footage is the deployable real-data path (`tools/heliora_side_det/pseudo_label.py`).

Kept COCO classes:

- `person` → pedestrian
- `bicycle`, `motorcycle` → motorcycle
- `car`, `bus`, `truck` → vehicle

## Real-image evaluation

Source: 120 frames from public HW4 TeslaCam clips (3 clips × 5 cameras: left/right repeater, left/right pillar, back). Teacher: OWLv2, score ≥ 0.30, NMS, ego-body and geometry filters. Spot-check of 18 overlays removed signpost false positives and confirmed rear-fisheye truck/car boxes and adjacent repeater vehicles. Ground truth is teacher + spot-check, not human-exhaustive labels. IoU 0.5, detector conf 0.25.

The first sim-only fine-tune scored well on synthetic val and poorly on real frames. That is why real-set recall is now the keep/reject gate.

### Real Tesla side/rear set (120 images, 484 reviewed boxes)

| Model | Precision | Recall | Vehicle recall |
|---|---:|---:|---:|
| Pretrained YOLOX-Nano | 0.579 | 0.213 | 0.213 |
| Sim-only fine-tune (previous deploy) | 0.347 | 0.157 | 0.157 |
| Retrain: randomised renders + COCO (**kept**) | 0.575 | **0.221** | 0.222 |

The retrained model improved real-set recall over the previous deploy (0.157 → 0.221) and slightly over the pretrained head, so it replaced `heliora_yolox_nano.onnx`.

### Official COCO val subset (80 images, 733 boxes) — forgetting check

| Model | Precision | Recall | Vehicle R | Motorcycle R | Pedestrian R |
|---|---:|---:|---:|---:|---:|
| Pretrained YOLOX-Nano | 0.665 | 0.431 | 0.442 | 0.429 | 0.425 |
| Sim-only fine-tune | 0.303 | 0.162 | 0.219 | 0.104 | 0.156 |
| Retrain: randomised renders + COCO | 0.702 | 0.403 | 0.380 | 0.445 | 0.395 |

The sim-only model forgot real photographs. Mixing COCO restored most of that recall.

Motorcycle/pedestrian counts on the Tesla eval set are too small after filtering to quote a stable per-class recall.

## Training (deployed weights)

- Rendered set: 160 scenes × 6 cameras = 960 images, domain randomisation on
- Mix-in: 280 COCO train2017 images with person/bicycle/car/motorcycle/bus/truck boxes
- Fine-tune starts from official YOLOX-Nano weights, 4 epochs, batch 8, lr 6e-5, CPU
- Loss 5.43 → 3.55
- Public Tesla frames were **not** used in this training set

Domain randomisation: lighting/gain, sun glare, sand haze, night, motion blur, asphalt/sky texture, and radial lens distortion scaled by each Tesla camera HFOV (repeater 80°, pillar 85°, rear/front-wide 120°).

## Owner TeslaCam pseudo-label pipeline

`training/teslacam` was not on the remote yet, so the pipeline implements the specified USB layout directly:

```text
TeslaCam/SavedClips|SentryClips|RecentClips/<timestamp>/<timestamp>-<camera>.mp4
cameras: front, left_repeater, right_repeater, left_pillar, right_pillar, back
```

```bash
python3 tools/heliora_side_det/pseudo_label.py \
  --teslacam /path/to/TeslaCam --out /path/to/out --finetune --device cuda
```

Windows + RTX 3090:

```bat
tools\heliora_side_det\windows\run_teslacam_finetune_3090.bat E:\TeslaCam
```

That footage is owned by the driver, so a later fine-tune on it is deployable. Do not point this trainer at the public eval clips.

## 3D tracks

Each 2D box is lifted with the camera’s calibrated ray / ground-plane intersection, blended with a class height prior at long range. The alpha-beta tracker emits ISO position `(x_m, y_m)`, relative velocity, lateral gap, closing speeds, class, confidence, and source camera.

## Planning fusion (Params, default OFF)

| Param | Default | Effect when ON |
|---|---|---|
| `HelioraMultiCam` | 0 | Daemon + fusion. Off → stock comma + CAN BSM |
| `HelioraSideDetector` | 0 | Documents tap-box detector enable (`--detect`) |
| `HelioraCutInLead` | 0 | Side/front-wide cut-in may add a **closer** longitudinal lead |
| `HelioraRearCross` | 0 | Rear-cross at low speed may add mild decel only |
| `HelioraLateralBuffer` | 0 | Distance-scaled buffer (0 m at 2.0 m gap → 0.25 m at ≤1.0 m) |

Fallback: disabled / missing / stale (>150 ms) → exact CAN BSM behaviour. Cut-in injection and rear-cross braking can only add caution. Panda limits were not modified.

## Latency

CPU ONNX Runtime on this VM, 640×400 letterboxed to 416: about 12 ms/camera. Jetson Orin NX FP16 estimate remains ~2.5–4 ms/camera, ~15–25 ms for five cameras sequential.

## Sim before/after

CPU Tesla-rig scenarios, detector on. Previous deploy = sim-only fine-tune. After = randomised+COCO retrain.

| Scenario | Detector off | Before (sim-only) | After (kept retrain) |
|---|---|---|---|
| Adjacent crowding | fallback PASS | occupancy both sides PASS (L21/R20) | occupancy both sides PASS (L21/R21) |
| Aggressive cut-in | fallback PASS | cut-in 13/21, right occ 21/21 PASS | cut-in 18/21, right occ 19/21 PASS |
| Fast rear approach | fallback PASS | left LC block 16/21 PASS | left LC block 17/21 PASS |
| Rear-cross pedestrian | fallback PASS | rear-cross 20/21 PASS | rear-cross 20/21 PASS |

All detector-on scenarios still PASS. No new sim regressions.

`sim/full` CPU suite vs `feature/multicam` remains 16 PASS / 1 pre-existing FAIL (`mount_tilt_extreme`). GPU MetaDrive `--multicam` was not run: this VM has no NVIDIA GPU.

## Unit tests

```text
pytest openpilot/system/heliora_multicam/tests/test_multicam.py \
       openpilot/system/heliora_multicam/tests/test_side_fusion.py \
       openpilot/system/heliora_multicam/tests/test_pseudo_label.py
22 passed
```

## VM specs

| | |
|---|---|
| `nproc` | 4 |
| CPU | Intel Xeon Processor, 4 cores, 1 thread/core, x86_64 KVM |
| RAM | 15 GiB total |
| GPU | none |
| Teacher / train / eval | CPU; OWLv2 ~4.5 s/frame at 640 px, YOLOX ~12 ms/frame |

## Reproduce

```bash
# real eval set (public TeslaCam, eval only)
PYTHONPATH=.:opendbc_repo python3 tools/heliora_side_det/collect_real_eval.py
PYTHONPATH=.:opendbc_repo python3 tools/heliora_side_det/filter_existing_labels.py
PYTHONPATH=.:opendbc_repo python3 tools/heliora_side_det/eval_real.py \
  --data /tmp/real_eval/dataset \
  --onnx openpilot/system/heliora_multicam/models/yolox_nano.onnx \
  --onnx openpilot/system/heliora_multicam/models/heliora_yolox_nano.onnx

# retrain mix
PYTHONPATH=.:opendbc_repo python3 tools/heliora_side_det/make_dataset.py --out /tmp/heliora_side_det_data_v2
PYTHONPATH=.:opendbc_repo python3 tools/heliora_side_det/mix_coco.py --sim /tmp/heliora_side_det_data_v2 --out /tmp/heliora_mix_v2
PYTHONPATH=.:opendbc_repo:/tmp/yolox/YOLOX python3 tools/heliora_side_det/finetune_yolox.py --data /tmp/heliora_mix_v2

PYTHONPATH=.:opendbc_repo python3 tools/heliora_sim/side_fusion_eval.py \
  --onnx openpilot/system/heliora_multicam/models/heliora_yolox_nano.onnx
```
