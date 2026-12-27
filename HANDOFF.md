# UAE sign-reader handoff

CPU work on this VM stopped so detector training can resume on an RTX 3090. The camera detector stays behind `HelioraUAESignDetector`, default OFF.

## Current accuracy

These are the last measured numbers. The YOLOX-S fine-tune was not started. The speed-digit run reached epoch 7 of 8 and had not exported an ONNX file.

Shipped detector, still the previous YOLOX-Nano CPU fine-tune (`openpilot/selfdrive/heliora/models/heliora_uae_signs.onnx`, 3,723,870 bytes):

| Metric | Value |
| --- | ---: |
| Merged val mAP@0.5 | 0.478 |
| Precision / recall | 0.633 / 0.442 |
| Speed-digit accuracy on localized val speed signs | 254 / 544 = 46.7% |
| Real ArTS held-out mAP@0.5 | 0.00 |
| Non-UAE distractor false-positive rate | 11 / 80 = 13.8% |

Wikimedia UAE photos, image-level class presence at confidence 0.25, visually checked: stop 5/6, give way 3/5, speed 60 0/1, no overtaking 0/2, roundabout 0/1.

Speed-digit classifier, MobileNetV3-Small fine-tuned from ImageNet weights, epoch 7, crop accuracy only:

| Split | Accuracy |
| --- | ---: |
| GTSRB official test speed crops | 0.8479 |
| Held-out synthetic UAE bilingual speed crops | 0.9006 |

Targets not yet met: merged val mAP@0.5 >= 0.75, end-to-end speed-digit accuracy >= 90%, distractor FPR <= 5%.

## What is already in the branch

- Data prep: `tools/uae_signs/build_detect_dataset.py`, `tools/uae_signs/merge_public_datasets.py`
- YOLOX-S fine-tune from COCO weights: `tools/uae_signs/finetune_yolox.py`
- Digit classifier: `tools/uae_signs/train_speed_digits.py`
- Eval: `tools/uae_signs/eval_detector.py`
- Runtime fusion: Tesla CAN is primary. The camera overrides only with confidence >= 0.85 and only when its limit is lower. Stop, give way, no overtaking, roundabout, and school zone are published on `HelioraUAESignContext`.

A rebuilt merged set was written on this VM only, not committed: `/tmp/uae_signs_data/merged_v2` with 8729 train and 1742 val images. Sources: synthetic UAE scenes 2600, GTSDB 741, GTSRB 2420, DFG 1310, TT100K 2200, augmented LISA 1200.

## Resume on the 3090

Datasets are not in git. Rebuild them, then fine-tune. Do not train from scratch.

```bash
# Synthetic UAE scenes on Gulf road backgrounds
PYTHONPATH=. python3 -m tools.uae_signs.build_detect_dataset \
  --out-dir /tmp/uae_signs_data/detect \
  --train-n 2200 --val-n 400 \
  --backgrounds /tmp/uae_signs_data/wikimedia/backgrounds \
  --arts-dir /tmp/uae_signs_data/arts/extracted

# Public sets already downloaded on the previous VM, if those archives are copied over:
# GTSDB, GTSRB, DFG, TT100K, and the CC BY 4.0 LISA YOLO export
# https://zenodo.org/records/15856539/files/AugmentedLisaTrafficSignDataset.zip
PYTHONPATH=. python3 -m tools.uae_signs.merge_public_datasets \
  --base-dir /tmp/uae_signs_data/detect \
  --out-dir /tmp/uae_signs_data/merged_v2 \
  --work-dir /tmp/uae_signs_data/extracted \
  --lisa-zip /path/to/AugmentedLisaTrafficSignDataset.zip

# YOLOX-S, Apache-2.0 COCO weights, release 0.1.1rc0
# SHA-256 f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30
PYTHONPATH=. python3 -m tools.uae_signs.finetune_yolox \
  --data-dir /tmp/uae_signs_data/merged_v2 \
  --out-dir /tmp/uae_signs_data/models_yolox_s \
  --arch yolox-s \
  --epochs 12 --batch-size 16 --img-size 416 \
  --freeze-backbone-epochs 2

PYTHONPATH=. python3 -m tools.uae_signs.train_speed_digits \
  --gtsrb-dir /tmp/uae_signs_data/extracted/gtsrb \
  --out-dir /tmp/uae_signs_data/models_digits \
  --epochs 12 --synth-per-speed 160

PYTHONPATH=. python3 -m tools.uae_signs.eval_detector \
  --model /tmp/uae_signs_data/models_yolox_s/heliora_uae_signs.onnx \
  --digit-model /tmp/uae_signs_data/models_digits/heliora_uae_speed_digits.onnx \
  --data-dir /tmp/uae_signs_data/merged_v2 \
  --img-size 416 \
  --neg-dir /tmp/uae_signs_data/detect/negatives \
  --real-dir /tmp/uae_signs_data/detect/real/images \
  --real-labels /tmp/uae_signs_data/detect/real/labels \
  --out /tmp/uae_signs_data/eval_yolox_s.json
```

Copy the exported ONNX files into `openpilot/selfdrive/heliora/models/` only after the 3090 eval. Keep them as regular git files, not Git LFS. Leave `HelioraUAESignDetector` OFF until real-image recall is acceptable.

## Sources that were not obtained

Official Mapillary Traffic Sign Dataset fully and partially annotated splits, and Mapillary Vistas, need the gated download or an API token. No token was present on this VM. The public Mapillary relabel mirror provided annotations only; the image zip returned HTTP 404. Roboflow Universe export pages returned HTTP 403. Official LISA UCSD URLs returned HTTP 404; the Zenodo LISA YOLO export was used instead.
