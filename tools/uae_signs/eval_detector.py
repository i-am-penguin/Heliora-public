#!/usr/bin/env python3
"""Evaluate the UAE sign detector: mAP@0.5, per-class P/R, digit accuracy, FP."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from openpilot.selfdrive.heliora.uae_signs import (
  CLASS_ID_TO_SIGN,
  SIGN_SPEED_MAP_KPH,
  UAE_SIGN_CLASSES,
  UAESignDetector,
  letterbox_image,
)


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
  xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
  xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
  inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
  area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
  area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
  return float(inter / (area_a + area_b - inter + 1e-9))


def load_yolo_labels(path: Path, w: int, h: int) -> list[tuple[int, np.ndarray]]:
  if not path.exists():
    return []
  out = []
  for line in path.read_text(encoding="utf-8").splitlines():
    parts = line.split()
    if len(parts) != 5:
      continue
    cls, cx, cy, bw, bh = parts
    cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
    out.append((int(cls), np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dtype=np.float32)))
  return out


def average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
  mrec = np.concatenate(([0.0], recalls, [1.0]))
  mpre = np.concatenate(([0.0], precisions, [0.0]))
  for i in range(mpre.size - 1, 0, -1):
    mpre[i - 1] = max(mpre[i - 1], mpre[i])
  idx = np.where(mrec[1:] != mrec[:-1])[0]
  return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_yolo_split(
  detector: UAESignDetector,
  images_dir: Path,
  labels_dir: Path,
  iou_thr: float = 0.5,
  conf_thr: float = 0.25,
) -> dict:
  detector.conf_threshold = conf_thr
  image_paths = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
  per_cls_scores: dict[int, list[tuple[float, int]]] = defaultdict(list)  # (conf, tp)
  per_cls_npos: dict[int, int] = defaultdict(int)
  tp = fp = fn = 0
  digit_total = digit_correct = 0
  speed_total = speed_correct = 0

  for img_path in image_paths:
    img = np.asarray(Image.open(img_path).convert("RGB"))
    h, w = img.shape[:2]
    gts = load_yolo_labels(labels_dir / (img_path.stem + ".txt"), w, h)
    for cid, _ in gts:
      per_cls_npos[cid] += 1
    dets = detector.detect(img, timestamp_s=0.0)
    matched = set()
    for det in dets:
      cid = None
      for i, sign in CLASS_ID_TO_SIGN.items():
        if sign == det.sign_class:
          cid = i
          break
      if cid is None:
        continue
      box = np.array(det.bbox_xyxy, dtype=np.float32)
      best_iou, best_j = 0.0, -1
      for j, (gc, gbox) in enumerate(gts):
        if j in matched or gc != cid:
          continue
        v = iou_xyxy(box, gbox)
        if v > best_iou:
          best_iou, best_j = v, j
      is_tp = best_iou >= iou_thr and best_j >= 0
      per_cls_scores[cid].append((det.confidence, 1 if is_tp else 0))
      if is_tp:
        matched.add(best_j)
        tp += 1
        gt_speed = SIGN_SPEED_MAP_KPH.get(det.sign_class)
        if gt_speed:
          speed_total += 1
          pred_speed = det.resolved_speed_kph()
          if abs(pred_speed - gt_speed) < 0.5:
            speed_correct += 1
            digit_correct += 1
          digit_total += 1
      else:
        fp += 1
    fn += max(0, len(gts) - len(matched))

  per_class = {}
  aps = []
  for cid, sign in CLASS_ID_TO_SIGN.items():
    scores = sorted(per_cls_scores.get(cid, []), key=lambda x: -x[0])
    npos = per_cls_npos.get(cid, 0)
    if not scores:
      prec = rec = ap = 0.0
      ctp = cfp = 0
    else:
      tps = np.array([s[1] for s in scores], dtype=np.float32)
      fps = 1.0 - tps
      ctp, cfp = int(tps.sum()), int(fps.sum())
      tpc, fpc = np.cumsum(tps), np.cumsum(fps)
      recalls = tpc / max(npos, 1)
      precisions = tpc / np.maximum(tpc + fpc, 1e-9)
      ap = average_precision(recalls, precisions) if npos else 0.0
      prec = ctp / max(ctp + cfp, 1)
      rec = ctp / max(npos, 1)
    if npos:
      aps.append(ap)
    per_class[sign.value] = {
      "n_gt": npos,
      "precision": round(float(prec), 4),
      "recall": round(float(rec), 4),
      "ap50": round(float(ap), 4),
      "tp": ctp,
      "fp": cfp,
    }

  return {
    "images": len(image_paths),
    "mAP50": round(float(np.mean(aps) if aps else 0.0), 4),
    "precision": round(tp / max(tp + fp, 1), 4),
    "recall": round(tp / max(tp + fn, 1), 4),
    "tp": tp,
    "fp": fp,
    "fn": fn,
    "speed_limit_digit_accuracy": round(digit_correct / max(digit_total, 1), 4),
    "speed_matches": speed_correct,
    "speed_total": speed_total,
    "per_class": per_class,
  }


def evaluate_negatives(detector: UAESignDetector, images_dir: Path, conf_thr: float = 0.35) -> dict:
  detector.conf_threshold = conf_thr
  paths = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
  fp_images = 0
  fp_dets = 0
  class_fp: dict[str, int] = defaultdict(int)
  for p in paths:
    img = np.asarray(Image.open(p).convert("RGB"))
    dets = detector.detect(img, timestamp_s=0.0)
    if dets:
      fp_images += 1
      fp_dets += len(dets)
      for d in dets:
        class_fp[d.sign_class.value] += 1
  return {
    "images": len(paths),
    "images_with_false_positive": fp_images,
    "false_positive_rate": round(fp_images / max(len(paths), 1), 4),
    "false_positive_detections": fp_dets,
    "fp_by_class": dict(class_fp),
  }


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", type=Path, required=True)
  ap.add_argument("--data-dir", type=Path, required=True)
  ap.add_argument("--split", default="val")
  ap.add_argument("--neg-dir", type=Path, default=None)
  ap.add_argument("--real-dir", type=Path, default=None)
  ap.add_argument("--real-labels", type=Path, default=None)
  ap.add_argument("--img-size", type=int, default=416)
  ap.add_argument("--digit-model", type=Path, default=None)
  ap.add_argument("--out", type=Path, default=None)
  args = ap.parse_args()

  det = UAESignDetector(
    model_path=args.model, input_size=args.img_size, conf_threshold=0.25, digit_model_path=args.digit_model,
  )
  report = {
    "model": str(args.model),
    "ready": det.ready,
    "synthetic": evaluate_yolo_split(det, args.data_dir / "images" / args.split, args.data_dir / "labels" / args.split),
  }
  if args.neg_dir:
    report["non_uae_negatives"] = evaluate_negatives(det, args.neg_dir)
  if args.real_dir and args.real_labels:
    report["real_held_out"] = evaluate_yolo_split(det, args.real_dir, args.real_labels)
  text = json.dumps(report, indent=2)
  print(text)
  if args.out:
    args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
  main()
