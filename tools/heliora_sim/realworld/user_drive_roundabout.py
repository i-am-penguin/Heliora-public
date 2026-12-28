#!/usr/bin/env python3
"""Build the Hamdan roundabout validation scenario from reconstructed drive tracks.

Source clips stay outside git. This file stores only the reconstructed geometry,
ego speed profile, and agent tracks derived from the vision detector.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "specs" / "user_drive_roundabout_val.json"


def _roundabout_centerline() -> list[list[float]]:
  pts = [[float(x), 0.0] for x in np.linspace(0.0, 36.0, 10)]
  radius = 26.0
  # Counter-clockwise circulating arc, first exit peeling off to the right.
  for a in np.linspace(0.0, np.pi / 2.0, 18):
    pts.append([36.0 + radius * np.sin(a), radius * (1.0 - np.cos(a))])
  end = pts[-1]
  for k in range(1, 16):
    pts.append([end[0] + 8.0 * k, end[1]])
  return pts


def build_spec() -> dict:
  # Ego speed profile read from the front-camera overlay.
  t = [0.0, 2.0, 4.0, 5.5, 10.0, 11.0, 12.0, 14.0, 16.0, 18.0, 20.0]
  kph = [8.0, 4.0, 1.0, 0.0, 0.0, 22.0, 28.0, 38.0, 43.0, 49.0, 55.0]
  v = [x / 3.6 for x in kph]
  center = _roundabout_centerline()
  # Integrate the logged speed into a coarse ego path along the centerline.
  s = [0.0]
  for i in range(1, len(t)):
    s.append(s[-1] + 0.5 * (v[i] + v[i - 1]) * (t[i] - t[i - 1]))
  return {
    "name": "validation_user_drive_hamdan_roundabout",
    "scene_id": "validation_user_drive_hamdan_roundabout",
    "source": "user_drive_validation",
    "duration_s": 20.0,
    "centerline": center,
    "ego_t": t,
    "ego_v": v,
    "ego_xy": [center[0], center[min(len(center) - 1, 8)]],
    "ego_yaw": [0.0, 0.0],
    "v_cruise_kph": 59.0,
    "reactive": False,
    "yield_stop": True,
    "require_right_signal": True,
    "exit_s": 36.0 + 26.0 * np.pi / 2.0,
    "tags": ["validation", "roundabout", "user_drive"],
    "agents": [
      # Circulating traffic reconstructed from front/left detections while ego held the yield line.
      {"id": "suv_1", "t": [5.2, 7.4, 9.0], "x": [54.0, 42.0, 24.0], "y": [12.0, 2.5, -16.0], "yaw": [0, 0, 0], "v": [8.5, 8.5, 8.5],
       "kind": "car", "length_m": 4.9, "width_m": 2.0, "reactive": False},
      {"id": "sedan_circ", "t": [7.0, 9.0, 10.6], "x": [56.0, 42.0, 22.0], "y": [12.0, 2.5, -16.0], "yaw": [0, 0, 0], "v": [9.0, 9.0, 9.0],
       "kind": "car", "length_m": 4.6, "width_m": 1.9, "reactive": False},
      {"id": "suv_2", "t": [8.4, 10.4, 12.0], "x": [55.0, 42.0, 22.0], "y": [12.0, 2.5, -16.0], "yaw": [0, 0, 0], "v": [8.0, 8.0, 8.0],
       "kind": "car", "length_m": 5.0, "width_m": 2.0, "reactive": False},
      {"id": "delivery_motorcycle", "t": [9.2, 10.6, 12.2], "x": [54.0, 42.0, 24.0], "y": [10.0, 2.2, -14.0], "yaw": [0, 0, 0], "v": [7.5, 7.5, 7.5],
       "kind": "cyclist", "length_m": 2.1, "width_m": 0.8, "reactive": False},
      # White sedan ahead after entry, from front detections around 12-18 s.
      {"id": "lead_sedan", "t": [11.5, 20.0], "x": [55.0, 150.0], "y": [18.0, 26.0], "yaw": [0, 0], "v": [11.0, 14.0],
       "kind": "car", "length_m": 4.6, "width_m": 1.9, "reactive": False},
      # Follower seen in the rear camera, closing while ego was stopped.
      {"id": "follower", "t": [0.0, 10.0, 20.0], "x": [-8.0, -6.0, 90.0], "y": [0.2, 0.1, 26.0], "yaw": [0, 0, 0],
       "v": [2.0, 0.0, 14.0], "kind": "car", "length_m": 4.8, "width_m": 1.9, "reactive": False,
       "yield_delay_s": 0.8, "yield_decel": 3.0},
    ],
  }


def main() -> int:
  OUT.parent.mkdir(parents=True, exist_ok=True)
  spec = build_spec()
  OUT.write_text(json.dumps(spec, indent=2))
  print(OUT)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
