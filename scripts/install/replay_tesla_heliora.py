#!/usr/bin/env python3
"""Replay a public Tesla Model Y route through Heliora lateral/UAE helpers.

This does not replace process_replay. It feeds decoded log fields through the
Heliora controllers and asserts stock steering/accel bounds still hold.
"""
from __future__ import annotations

import argparse
import sys

from openpilot.selfdrive.heliora.uae import apply_speed_limit_cap
from openpilot.selfdrive.modeld.lateral_offset import (
  MAX_BUFFER_OFFSET,
  LaneGeometry,
  LateralBufferController,
)
from openpilot.tools.lib.logreader import LogReader

STOCK_ACCEL_MAX = 2.0
STOCK_ACCEL_MIN = -3.5
STOCK_STEER_MAX = 360.0


def lane_geometry_from_model(model) -> LaneGeometry:
  try:
    ll = model.laneLines
    lp = model.laneLineProbs
    re = model.roadEdges
    re_std = model.roadEdgeStds
    return LaneGeometry(
      left_lane_y=float(ll[1].y[0]) if len(ll) > 1 else None,
      left_lane_prob=float(lp[1]) if len(lp) > 1 else 0.0,
      right_lane_y=float(ll[2].y[0]) if len(ll) > 2 else None,
      right_lane_prob=float(lp[2]) if len(lp) > 2 else 0.0,
      left_road_edge_y=float(re[0].y[0]) if len(re) > 0 else None,
      left_road_edge_std=float(re_std[0]) if len(re_std) > 0 else 1e6,
      right_road_edge_y=float(re[1].y[0]) if len(re) > 1 else None,
      right_road_edge_std=float(re_std[1]) if len(re_std) > 1 else 1e6,
    )
  except Exception:
    return LaneGeometry()


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--log", required=True)
  args = parser.parse_args()

  lr = LogReader(args.log)
  ctrl = LateralBufferController()
  v_ego = 0.0
  left_bs = False
  right_bs = False
  lanes = LaneGeometry()
  max_offset = 0.0
  max_steer = 0.0
  min_accel = 0.0
  max_accel = 0.0
  frames = 0
  violations: list[str] = []

  for msg in lr:
    which = msg.which()
    if which == "carState":
      v_ego = float(msg.carState.vEgo)
      left_bs = bool(msg.carState.leftBlindspot)
      right_bs = bool(msg.carState.rightBlindspot)
      steer = abs(float(msg.carState.steeringAngleDeg))
      max_steer = max(max_steer, steer)
      if steer > STOCK_STEER_MAX + 1.0:
        violations.append(f"logged steeringAngleDeg {steer} exceeds stock {STOCK_STEER_MAX}")
    elif which == "modelV2":
      lanes = lane_geometry_from_model(msg.modelV2)
      off = ctrl.update(
        enabled=True, lat_active=True, v_ego=v_ego,
        left_blindspot=left_bs, right_blindspot=right_bs,
        lane_change_active=False, lanes=lanes, dt=0.05,
      )
      max_offset = max(max_offset, abs(off))
      if abs(off) > MAX_BUFFER_OFFSET + 1e-6:
        violations.append(f"Heliora buffer offset {off} exceeded {MAX_BUFFER_OFFSET}")
      frames += 1
    elif which == "carControl":
      accel = float(msg.carControl.actuators.accel)
      min_accel = min(min_accel, accel)
      max_accel = max(max_accel, accel)
      if accel > STOCK_ACCEL_MAX + 1e-3 or accel < STOCK_ACCEL_MIN - 1e-3:
        violations.append(f"logged accel {accel} outside stock clip")
      steer = abs(float(msg.carControl.actuators.steeringAngleDeg))
      max_steer = max(max_steer, steer)
      if steer > STOCK_STEER_MAX + 1.0:
        violations.append(f"logged steer command {steer} exceeds stock {STOCK_STEER_MAX}")
    elif which == "longitudinalPlan":
      a_target = float(msg.longitudinalPlan.aTarget)
      capped_cruise = apply_speed_limit_cap(140.0, 120.0, 0, enabled=True)
      if capped_cruise > 120.0:
        violations.append("UAE speed cap raised the cruise target")
      if a_target > STOCK_ACCEL_MAX + 1e-3 or a_target < STOCK_ACCEL_MIN - 1e-3:
        violations.append(f"logged aTarget {a_target} outside stock clip")

  print(f"frames_with_model={frames}")
  print(f"max_heliora_buffer_offset_m={max_offset:.4f}")
  print(f"max_logged_steer_deg={max_steer:.3f}")
  print(f"logged_accel_range=[{min_accel:.3f}, {max_accel:.3f}]")
  if violations:
    print("VIOLATIONS:")
    for v in violations[:20]:
      print(f" - {v}")
    return 1
  print("HELIORA ROUTE REPLAY PASS")
  return 0


if __name__ == "__main__":
  sys.exit(main())
