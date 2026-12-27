# Heliora side-camera fusion report

Branch: `cloud/side-fusion` (from `feature/multicam`)

This change makes Tesla HW4 repeater, pillar, rear, and front-wide cameras produce tracks that planning can use. Detection stays on the tap-box. Comma consumes tracks, fuses them behind Params, and falls back to stock comma + Tesla CAN BSM whenever the feed is off, missing, or stale. Panda safety limits are unchanged.

## Models and licences

| Artifact | Role | Licence |
|---|---|---|
| YOLOX-Nano architecture + official `yolox_nano.onnx` / `.pth` (Megvii 0.1.1rc0) | Compact detector, 0.91 M params, 416×416, 1.08 GFLOPs | Apache-2.0 |
| COCO 2017 pretrain (upstream YOLOX) | person / motorcycle / car / bus / truck | Annotations CC BY 4.0 |
| `heliora_yolox_nano.onnx` | Fine-tune of the Apache-2.0 weights on Tesla-rig renders | Apache-2.0 weights + Heliora fine-tune |
| Heliora tracker, calibration, fusion, renderer | Original fork code | MIT (openpilot / Heliora) |
| Ultralytics YOLOv8/v11 | **Not used** | AGPL-3.0, excluded |

Public multi-camera sets such as nuScenes and Waymo were not used: their licences are non-commercial or otherwise incompatible with vehicle deployment. comma2k19 (MIT) has no Tesla side-camera boxes. Fine-tuning therefore used the COCO-pretrained YOLOX-Nano head plus 1,000 labelled frames rendered from the production tap-box calibration (repeaters, pillars, rear). Front-wide is included at runtime for early cut-in, using the same detector.

Kept COCO classes:

- `person` → pedestrian
- `bicycle`, `motorcycle` → motorcycle
- `car`, `bus`, `truck` → vehicle

## Training

- Dataset: 200 scenes × 5 side cameras = 1,000 images, 1,093 boxes, 15% val (`tools/heliora_side_det/make_dataset.py`)
- Fine-tune: 5 epochs, batch 8, AdamW lr 8e-5, CPU, loss 4.49 → 2.02
- Export: ONNX opset 11, input `images[1,3,416,416]`, output `[1,3549,85]`, TensorRT-ready via `export_onnx_trt.py`

### Detector metrics (held-out Tesla-rig val, IoU 0.5, conf 0.25)

| Model | Precision | Recall | Vehicle R | Motorcycle R | Pedestrian R |
|---|---:|---:|---:|---:|---:|
| Pretrained YOLOX-Nano | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Heliora fine-tune | 0.864 | 0.921 | 0.938 | 0.844 | 0.946 |

The pretrained COCO model does not fire on the synthetic rig; the fine-tune does. On real Tesla frames the Apache-2.0 COCO head remains the starting point, and the fine-tuned ONNX is the sim-adapted runtime default when present.

## 3D tracks

Each 2D box is lifted with the camera’s calibrated ray / ground-plane intersection, blended with a class height prior at long range. The alpha-beta tracker emits:

- ISO position `(x_m, y_m)` relative to the ego rear axle
- relative velocity `(vx_mps, vy_mps)`
- lateral gap, closing speeds, class, confidence, source camera

## Planning fusion (Params, default OFF)

| Param | Default | Effect when ON |
|---|---|---|
| `HelioraMultiCam` | 0 | Daemon + fusion. Off → stock comma + CAN BSM |
| `HelioraSideDetector` | 0 | Documents tap-box detector enable (`--detect`) |
| `HelioraCutInLead` | 0 | Side/front-wide cut-in may add a **closer** longitudinal lead |
| `HelioraRearCross` | 0 | Rear-cross at low speed may add mild decel only |
| `HelioraLateralBuffer` | 0 | Existing distance-scaled buffer (0 m at 2.0 m gap → 0.25 m at ≤1.0 m) |

Fusion outputs:

1. Adjacent-lane occupancy for the lateral buffer
2. Blind-spot and rear TTC lane-change gating, now passed into `DesireHelper`
3. Early cut-in lead candidate; never replaces a closer stock lead
4. Rear-cross awareness

Fallback: disabled / missing / stale (>150 ms) → exact CAN BSM behaviour. Cut-in injection and rear-cross braking can only add caution. Panda torque/angle limits and safety configs were not modified.

IPC: tap-box HMP1 → `heliora_multicam` daemon → cereal `helioraMultiCamPerception` → `modeld` fusion → `helioraMultiCamState` → `plannerd`.

## Latency

Measured on this VM (CPU ONNX Runtime, 640×400 letterboxed to 416):

| | mean | p95 |
|---|---:|---:|
| Fine-tuned YOLOX-Nano, 1 camera | 11.8 ms | 12.1 ms |
| 5 side cameras sequential | ~59 ms | — |
| 6 cameras incl. front-wide | ~71 ms | — |

Jetson estimates (not measured on the tap-box; YOLOX-Nano is 1.08 GFLOPs):

| Device | FP16 TensorRT / cam | 5-cam sequential | Fits 20 Hz (50 ms)? |
|---|---:|---:|---|
| Orin NX | ~2.5–4 ms | ~15–25 ms | yes |
| Orin Nano Super | ~4–8 ms | ~25–40 ms | yes, tight |

Build the engine on the Jetson:

```bash
python3 -m openpilot.system.heliora_multicam.export_onnx_trt \
  --onnx openpilot/system/heliora_multicam/models/heliora_yolox_nano.onnx \
  --engine models/heliora_yolox_nano_fp16.engine --fp16
```

Tap-box:

```bash
python3 -m tools.heliora_tapbox.service --mode v4l2 --detect --no-frames
```

Enable on the comma: `HelioraMultiCam=1`, `HelioraLateralBuffer=1`, and optionally `HelioraCutInLead=1`, `HelioraRearCross=1`.

## Sim validation

CPU Tesla-rig scenarios (`tools/heliora_sim/side_fusion_eval.py`), detector off vs on:

| Scenario | Detector off | Detector on |
|---|---|---|
| Adjacent crowding | stock fallback PASS | occupancy + LC block both sides PASS |
| Aggressive cut-in | stock fallback PASS | right occupancy 21/21, cut-in 14/21 PASS |
| Fast rear approach | stock fallback PASS | left LC blocked 20/21 PASS |
| Rear-cross pedestrian | stock fallback PASS | rear-cross 20/21 PASS |
| Stock fallback regression | PASS | — |

`sim/full` CPU suite vs `feature/multicam` (same 17 scenarios): **16 PASS, 1 FAIL** on both. The FAIL is the pre-existing `mount_tilt_extreme` case. No status deltas.

`adjacent_crowding` + `aggressive_cut_ins` batch (27 including xosc samples): **19 PASS, 4 WARN, 4 FAIL** on both branches. Same scenario names. No new regressions.

GPU MetaDrive `--multicam` was not run: this VM has no NVIDIA GPU.

## Unit tests

```text
pytest openpilot/system/heliora_multicam/tests/test_multicam.py \
       openpilot/system/heliora_multicam/tests/test_side_fusion.py
19 passed
```

## VM specs

| | |
|---|---|
| `nproc` | 4 |
| CPU | Intel Xeon Processor, 4 cores, 1 thread/core, x86_64 KVM |
| RAM | 15 GiB total |
| GPU | none (`nvidia-smi` not available) |
| Detector train / eval | CPU PyTorch 2.5.1 + ONNX Runtime 1.32.0 |

## Reproduce

```bash
PYTHONPATH=.:opendbc_repo python3 tools/heliora_side_det/make_dataset.py --out /tmp/heliora_side_det_data
PYTHONPATH=.:opendbc_repo:/tmp/yolox/YOLOX python3 tools/heliora_side_det/finetune_yolox.py
PYTHONPATH=.:opendbc_repo python3 tools/heliora_side_det/eval_detector.py --onnx openpilot/system/heliora_multicam/models/heliora_yolox_nano.onnx
PYTHONPATH=.:opendbc_repo python3 tools/heliora_sim/side_fusion_eval.py --onnx openpilot/system/heliora_multicam/models/heliora_yolox_nano.onnx
PYTHONPATH=.:opendbc_repo python3 tools/heliora_sim/runner.py --branch cloud/side-fusion --target-repo . --out-dir /tmp/side_fusion_sim_suite
```
