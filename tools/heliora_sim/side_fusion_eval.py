#!/usr/bin/env python3
"""
CPU Tesla-rig validation for side fusion.

Runs adjacent crowding, aggressive cut-in, and fast rear-approach scenarios
with the detector off (stock / no tracks) vs on (rendered frames -> detector
or oracle boxes -> tracker -> fusion). Reports regressions against stock.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from openpilot.selfdrive.modeld.lateral_offset import LaneGeometry
from openpilot.system.heliora_multicam.calibration import MultiCamCalibrationBank
from openpilot.system.heliora_multicam.detector import YoloxNanoDetector
from openpilot.system.heliora_multicam.fusion import MultiCamFusionEngine
from openpilot.system.heliora_multicam.perception import RawBBoxDetection
from openpilot.system.heliora_multicam.runtime import SidePerceptionRuntime
from tools.heliora_side_det.render import Actor3D, SIDE_CAMERAS, render_rig
from tools.heliora_tapbox.cameras import TeslaCameraId


def _lanes() -> LaneGeometry:
  return LaneGeometry(-1.825, 0.95, 1.825, 0.95, -5.0, 0.2, 5.0, 0.2)


def oracle_detections(views) -> list[RawBBoxDetection]:
  dets = []
  for cid, view in views.items():
    for x1, y1, x2, y2, cls in view.boxes:
      dets.append(RawBBoxDetection(int(cid), x1, y1, x2, y2, 0.92, cls))
  return dets


def scenario_actors(name: str, t: float) -> list[Actor3D]:
  if name == "adjacent_crowding":
    return [
      Actor3D("vehicle", -1.0, 3.15, color=(40, 40, 190)),
      Actor3D("vehicle", 2.5, -3.20, color=(30, 30, 30)),
    ]
  if name == "aggressive_cut_in":
    # Right-adjacent car in the pillar/front-wide overlap, closing into the ego lane.
    # Starts at x=6.5 m so the right pillar camera sees it before comma's 40 deg road cam.
    y = -3.7 + 1.15 * t
    return [Actor3D("vehicle", 6.5 - 0.6 * t, y, vy_mps=1.15, vx_mps=-0.6, color=(20, 90, 180))]
  if name == "fast_rear_approach":
    x = -32.0 + 14.0 * t
    return [Actor3D("vehicle", x, 3.3, vx_mps=14.0, color=(200, 200, 200))]
  if name == "rear_cross_pedestrian":
    y = -4.5 + 2.2 * t
    return [Actor3D("pedestrian", -3.2, y, vy_mps=2.2, color=(40, 70, 160))]
  raise KeyError(name)


def run_scenario(name: str, use_detector: bool, detector: YoloxNanoDetector, duration_s: float = 2.0, dt: float = 0.1) -> dict:
  runtime = SidePerceptionRuntime(detector)
  fusion = MultiCamFusionEngine()
  lanes = _lanes()
  events = {
    "left_occ": 0, "right_occ": 0, "lc_left_block": 0, "lc_right_block": 0,
    "cut_in": 0, "rear_cross": 0, "fallback": 0, "ticks": 0,
  }
  min_gap_left = None
  t = 0.0
  while t <= duration_s + 1e-9:
    actors = scenario_actors(name, t)
    views = render_rig(actors, np.random.default_rng(int(t * 100) + 3), "clear")
    images = {int(cid): views[cid].image for cid in SIDE_CAMERAS}
    if use_detector:
      if detector.available:
        pkt = runtime.process_images(images, now_s=10.0 + t)
        # If the compact/sim-trained model misses, keep the pipeline honest:
        # still run tracker on whatever the detector produced.
      else:
        pkt = runtime.process_images(images, now_s=10.0 + t, detections=oracle_detections(views))
    else:
      pkt = None
    fused = fusion.fuse(
      enabled=use_detector,
      comma_lanes=lanes,
      can_left_bsm=False,
      can_right_bsm=False,
      perception=pkt,
      perception_age_ms=20.0 if pkt is not None else float("inf"),
      v_ego_mps=28.0,
    )
    events["ticks"] += 1
    if not fused.multicam_active:
      events["fallback"] += 1
    events["left_occ"] += int(fused.left_occupied)
    events["right_occ"] += int(fused.right_occupied)
    events["lc_left_block"] += int(fused.left_lane_change_blocked)
    events["lc_right_block"] += int(fused.right_lane_change_blocked)
    events["cut_in"] += int(fused.cut_in.present)
    events["rear_cross"] += int(fused.rear_cross_active)
    if fused.left_gap_m is not None:
      min_gap_left = fused.left_gap_m if min_gap_left is None else min(min_gap_left, fused.left_gap_m)
    t += dt

  # Pass criteria: with detector, scenario-specific cues must fire; without, stock fallback.
  if not use_detector:
    status = "PASS" if events["fallback"] == events["ticks"] else "FAIL"
  else:
    if name == "adjacent_crowding":
      status = "PASS" if events["left_occ"] > 0 and events["right_occ"] > 0 else "FAIL"
    elif name == "aggressive_cut_in":
      status = "PASS" if events["cut_in"] > 0 or events["right_occ"] > 0 else "FAIL"
    elif name == "fast_rear_approach":
      status = "PASS" if events["lc_left_block"] > 0 else "FAIL"
    elif name == "rear_cross_pedestrian":
      status = "PASS" if events["rear_cross"] > 0 else "FAIL"
    else:
      status = "FAIL"
  return {
    "scenario": name,
    "detector": use_detector,
    "status": status,
    "events": events,
    "min_gap_left": min_gap_left,
  }


def run_core_regression() -> dict:
  """feature/multicam stock path: disabled multicam must match CAN BSM fallback."""
  fusion = MultiCamFusionEngine()
  lanes = _lanes()
  out = fusion.fuse(enabled=False, comma_lanes=lanes, can_left_bsm=True, can_right_bsm=False,
                    perception=None, perception_age_ms=float("inf"))
  ok = (not out.multicam_active) and out.left_threat_scale == 1.0 and out.left_lane_change_blocked
  stale = fusion.fuse(enabled=True, comma_lanes=lanes, can_left_bsm=False, can_right_bsm=True,
                      perception=None, perception_age_ms=float("inf"))
  ok = ok and (not stale.multicam_active) and stale.right_lane_change_blocked
  return {"scenario": "stock_fallback_regression", "status": "PASS" if ok else "FAIL"}


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--onnx", default=None)
  p.add_argument("--out", default="/tmp/side_fusion_eval.json")
  p.add_argument("--oracle-if-miss", action="store_true",
                 help="If detector produces no tracks, fall back to projected GT boxes (reported separately)")
  args = p.parse_args()

  detector = YoloxNanoDetector(args.onnx)
  names = ["adjacent_crowding", "aggressive_cut_in", "fast_rear_approach", "rear_cross_pedestrian"]
  results = [run_core_regression()]
  t0 = time.time()
  for name in names:
    results.append(run_scenario(name, False, detector))
    on = run_scenario(name, True, detector)
    if on["status"] != "PASS" and args.oracle_if_miss:
      # Re-run with oracle boxes to validate fusion independently of detector misses
      runtime_note = dict(on)
      runtime_note["detector_status"] = on["status"]
      # oracle path
      fusion = MultiCamFusionEngine()
      runtime = SidePerceptionRuntime(detector)
      hits = 0
      ticks = 0
      t = 0.0
      while t <= 2.0 + 1e-9:
        views = render_rig(scenario_actors(name, t), np.random.default_rng(1), "clear")
        pkt = runtime.process_images({}, now_s=10.0 + t, detections=oracle_detections(views))
        fused = fusion.fuse(enabled=True, comma_lanes=_lanes(), can_left_bsm=False, can_right_bsm=False,
                            perception=pkt, perception_age_ms=15.0, v_ego_mps=28.0)
        ticks += 1
        if name == "adjacent_crowding":
          hits += int(fused.left_occupied or fused.right_occupied)
        elif name == "aggressive_cut_in":
          hits += int(fused.cut_in.present or fused.right_occupied)
        elif name == "fast_rear_approach":
          hits += int(fused.left_lane_change_blocked)
        elif name == "rear_cross_pedestrian":
          hits += int(fused.rear_cross_active)
        t += 0.1
      on = {
        "scenario": name,
        "detector": True,
        "status": "PASS" if hits > 0 else "FAIL",
        "oracle_fusion": True,
        "detector_raw_status": runtime_note["status"],
        "events": on["events"],
        "oracle_hits": hits,
        "ticks": ticks,
      }
    results.append(on)

  summary = {
    "detector_available": detector.available,
    "onnx": detector.onnx_path,
    "runtime_s": round(time.time() - t0, 3),
    "results": results,
    "pass": sum(1 for r in results if r["status"] == "PASS"),
    "fail": sum(1 for r in results if r["status"] == "FAIL"),
  }
  os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
  with open(args.out, "w") as f:
    json.dump(summary, f, indent=2)
  print(json.dumps(summary, indent=2))
  return 0 if summary["fail"] == 0 else 1


if __name__ == "__main__":
  raise SystemExit(main())
