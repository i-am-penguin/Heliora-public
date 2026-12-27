# Heliora UAE sign detector

CPU fine-tune of a pretrained detector for the 32 bilingual UAE sign classes on `feature/uae-perception`. The camera detector stays behind `HelioraUAESignDetector`, default **OFF**.

## Pretrained starting point

The shipped model was **not** trained from scratch.

| Item | Value |
| --- | --- |
| Architecture | YOLOX-Nano, depthwise, 0.91M parameters |
| Starting weights | Megvii `yolox_nano.pth`, COCO, release `0.1.1rc0` |
| URL | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth |
| SHA-256 | `cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b` |
| Licence | Apache-2.0 |
| What was kept | Backbone, FPN, regression and objectness tensors (636 tensors) |
| What was replaced | COCO classification heads, reinitialized for 32 UAE classes (6 tensors) |
| Export | ONNX opset 17, input `1x3x416x416` RGB 0–1, output `1x36x3549` |
| Size | 3,723,870 bytes (under 10 MB) |
| Path | `openpilot/selfdrive/heliora/models/heliora_uae_signs.onnx` |

The ONNX file is a regular git object, not Git LFS. This repo's CI pulls LFS from the openpilot Hugging Face bucket, which does not contain fork-only weights.

Fine-tune schedule on this VM: 6 epochs from the COCO weights, then 2 further epochs after TT100K frames were added. Backbone LR was 0.1× the head LR.

## VM used for this run

| Spec | Value |
| --- | --- |
| `nproc` | 4 |
| CPU | Intel Xeon Processor (KVM) |
| RAM | 15 GiB |
| GPU | none (`nvidia-smi` not present; `torch.cuda.is_available()` is false) |
| Torch | 2.16.0+cpu |

## Data sources

| Source | Images used | Licence | Role |
| --- | ---: | --- | --- |
| Heliora synthetic UAE scenes | 1680 (1400 train + 280 val, plus held-out split bookkeeping inside the base set) | MIT (repo generator) | Primary UAE bilingual / VMS / fog / school / Salik / Darb scenes |
| Wikimedia Commons UAE sign diagrams, rasterised | 71 templates, composited into the synthetic scenes | PD-ineligible / public domain diagrams | Real UAE sign faces for speed, stop, give way, no overtaking, roundabout, tunnel, min speed |
| Wikimedia Commons in situ UAE photos | 60 photos collected after the fine-tune; used only as a held-out real set, not for training | CC BY 2.0/2.5/3.0/4.0, CC BY-SA 1.0/2.0/3.0/4.0, and public domain | Real UAE road scenes. Photos are not committed. Commons had no licensed Salik or school-zone photos |
| ArTS test split (Mendeley) | 114 crops composited into training scenes; 75 close-ups held out; 329 unmapped crops used as negatives | CC BY 4.0 | Real Saudi/GCC sign photos |
| ArTS train split | 0 | CC BY 4.0 | Download returned HTTP 403 on this VM |
| GTSDB FullIJCNN2013 | 741 | Official ERDA archive states no licence | Mapped German full frames |
| GTSRB training crops | 880 composited samples | Official ERDA archive states no licence | Mapped speed / stop / give way / no-overtaking crops |
| DFG Traffic Sign Dataset | 1310 | CC BY-NC-SA 4.0 | Mapped Slovenian codes II-1, II-2, II-28, II-29, II-30-* |
| TT100K 2021 | 1200 | CC BY-NC 4.0 | Mapped `pl30`–`pl120`. Zip extract reported CRC errors; readable annotated frames were still ingested |
| LISA Traffic Sign Dataset | 0 | Academic licence | Public UCSD URLs returned HTTP 404 |
| Mapillary Traffic Sign Dataset | 0 | CC BY-NC-SA 4.0 plus Research Use License; download links are emailed after accepting terms | Not obtainable without that gated download |
| Mapillary street imagery of UAE roads | 0 | Mapillary API requires a client token; none was available | Not downloaded |
| Roboflow Universe UAE / Arabic sets | 0 | Several cards say CC BY 4.0 | Export requires a Roboflow API key; none was available |
| Kaggle Jordanian Arabic signs | 0 | CC BY-NC-SA 4.0 | Not downloaded |
| Hugging Face Arabic / road-sign sets | 0 | Mixed; some cards have no licence | Not downloaded |
| YouTube UAE dashcam frames | 0 | YouTube Terms of Service do not grant a download licence for arbitrary dashcam videos | Not downloaded |
| OWLv2 / Grounding DINO auto-labels | 0 | Both teachers are Apache-2.0 | Not run on this CPU-only VM |

NC and unstated-licence sets were ingested because the later instruction was to use all publicly reachable data. Weights fine-tuned on DFG and TT100K inherit those **non-commercial** terms. Do not treat the shipped ONNX as cleared for commercial redistribution. GTSRB and GTSDB have no stated licence on the official archives.

Class mapping kept a detection only when the source label matched one of the 32 Heliora classes. Other signs in those frames were left unlabeled, so they act as background.

## Metrics

Held-out merged validation split: 1002 images, including synthetic UAE scenes and mapped GTSDB, GTSRB, DFG and TT100K frames. Confidence threshold 0.25, IoU 0.5.

| Metric | Value |
| --- | ---: |
| mAP@0.5 | 0.478 |
| Precision | 0.633 |
| Recall | 0.442 |
| True positives / false positives / false negatives | 564 / 327 / 711 |

Speed-limit digit accuracy is **not** the class-conditional true-positive rate. Among validation speed signs that were localized at IoU ≥ 0.5, the predicted speed matched the posted speed on **254 / 544 = 46.7%**. Frequent confusions: 120→80 (37), 120→100 (26), 100→80 (17), 60→80 (16). `speed_120` and `speed_130` had recall 0 at the 0.25 threshold.

Real held-out ArTS close-ups: 75 images, mAP@0.5 **0.00**, recall **0.00**, 6 false-positive detections. The CPU fine-tune did not transfer to those real crops.

A later Wikimedia Commons pull collected 60 licensed in situ UAE photos (33 CC BY 3.0, 8 CC BY-SA 2.0, 5 CC BY-SA 4.0, 4 CC BY-SA 3.0, 3 CC BY 2.0, 3 public domain, 2 CC BY 4.0, 1 CC BY 2.5, 1 CC BY-SA 1.0). These photos have no bounding boxes, so the score below is image-level class presence at confidence 0.25, after a visual check of the mapped-class frames. It is not mAP.

| Visually confirmed class | Images | Detector named that class |
| --- | ---: | ---: |
| stop | 6 | 5 |
| give_way | 5 | 3 |
| speed_60 | 1 | 0 (predicted `speed_50` at 0.40) |
| no_overtaking | 2 | 0 |
| roundabout_ahead | 1 | 0 |

Stop and give-way transferred to several real UAE street photos. The close-up `Stop sign UAE.jpg` was missed. Speed 60, no overtaking, and the roundabout warning were missed. Across all 60 photos the detector emitted a box on 11 images. Clear false classes included `speed_80` on a Sharjah directional gantry and `stop` at 0.33 on a fog/warning stack. One `give_way` call on Mussafah pic 11 matched a give-way sign that the collection note had described only as a warning.

Commons had no licensed Salik or school-zone photos. SVG speed limits found were 30/40/60/80/100/120; 50/90/110/140 were not on Commons. A 3090 run with more real UAE frames is required before enabling the detector on the car.

Non-UAE / unmapped distractor scenes: 80 images, false-positive rate **13.8%** (11/80). False classes included stop, no overtaking, give way and speed_70.

### Per-class precision / recall on the merged val split

| Class | GT | Precision | Recall | AP@0.5 |
| --- | ---: | ---: | ---: | ---: |
| speed_30 | 97 | 0.525 | 0.320 | 0.278 |
| speed_40 | 101 | 0.630 | 0.287 | 0.278 |
| speed_50 | 96 | 0.426 | 0.240 | 0.195 |
| speed_60 | 84 | 0.636 | 0.167 | 0.139 |
| speed_70 | 60 | 0.692 | 0.450 | 0.411 |
| speed_80 | 81 | 0.261 | 0.222 | 0.129 |
| speed_90 | 20 | 0.429 | 0.450 | 0.276 |
| speed_100 | 73 | 0.339 | 0.274 | 0.156 |
| speed_110 | 21 | 0.455 | 0.238 | 0.230 |
| speed_120 | 57 | 0.000 | 0.000 | 0.000 |
| speed_130 | 13 | 0.000 | 0.000 | 0.000 |
| speed_140 | 13 | 0.200 | 0.231 | 0.055 |
| speed_160 | 12 | 0.304 | 0.583 | 0.329 |
| vms_speed_60 | 17 | 1.000 | 0.177 | 0.177 |
| vms_speed_80 | 11 | 0.167 | 0.546 | 0.191 |
| vms_speed_100 | 14 | 0.450 | 0.643 | 0.455 |
| vms_speed_120 | 21 | 0.000 | 0.000 | 0.000 |
| vms_fog_80 | 13 | 1.000 | 0.846 | 0.846 |
| school_zone | 15 | 0.933 | 0.933 | 0.933 |
| school_zone_30 | 16 | 1.000 | 1.000 | 1.000 |
| no_overtaking | 54 | 0.811 | 0.556 | 0.546 |
| no_overtaking_trucks | 53 | 0.722 | 0.491 | 0.453 |
| roundabout_ahead | 15 | 0.684 | 0.867 | 0.853 |
| give_way | 126 | 0.925 | 0.778 | 0.775 |
| stop | 85 | 0.909 | 0.706 | 0.697 |
| no_lane_change | 12 | 0.923 | 1.000 | 1.000 |
| toll_gate_salik | 12 | 0.923 | 1.000 | 0.987 |
| toll_gate_darb | 22 | 1.000 | 1.000 | 1.000 |
| tunnel_ahead | 10 | 1.000 | 0.900 | 0.900 |
| min_speed_60 | 19 | 0.867 | 0.684 | 0.677 |
| min_speed_80 | 18 | 0.640 | 0.889 | 0.781 |
| min_speed_100 | 14 | 0.800 | 0.571 | 0.556 |

## Runtime

`uae_signd` starts only when `HelioraUAE`, `HelioraUAECameraSigns` and `HelioraUAESignDetector` are on. It reads the road camera, runs the ONNX detector, fuses CAN + camera + OSM with the existing lowest-limit rule, and writes `HelioraUAEFusedLimitKph`. Speed-affecting controls remain separately opt-in and default OFF.

## Next steps for a full RTX 3090 run

1. Draw boxes on the 60 Wikimedia UAE photos, and obtain a Mapillary token plus Roboflow exports for more real UAE frames. Keep NC sources out of any weights that must stay commercially redistributable.
2. Run OWLv2 or Grounding DINO (Apache-2.0) on those UAE frames and review the auto-labels before training.
3. Fine-tune again from the same YOLOX-Nano COCO checkpoint, not from random initialization, at 416 or 640, batch 32–64, for enough epochs to fit in a few hours on 24 GB. Add the real UAE frames to training only after a held-out split is frozen.
4. Re-measure mAP, per-class precision/recall, speed-digit accuracy and non-UAE false positives on that held-out real UAE set.
5. Leave `HelioraUAESignDetector` OFF until that real-image recall is acceptable.
