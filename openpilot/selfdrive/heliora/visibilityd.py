#!/usr/bin/env python3
"""Looks twice a second at how much contrast the road camera has left, and publishes helioraVisibility."""
from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np

from openpilot.cereal import log, messaging
from openpilot.cereal.visionipc import VisionStreamType
from msgq.visionipc import VisionIpcClient
from openpilot.common.hardware import PC
from openpilot.common.swaglog import cloudlog
from openpilot.common.transformations.camera import DEVICE_CAMERAS, get_view_frame_from_calib_frame, vp_from_ke
from openpilot.selfdrive.heliora.vision_runtime import CORES
from openpilot.selfdrive.heliora.visibility import LOOK_HZ, View, VisibilityTracker, horizon_contrast

CALIBRATED = log.ExtrinsicsCalibration.Status.calibrated


def make_message(view: View, contrast: float = 0.0, reason: str = "") -> Any:
  msg = messaging.new_message("helioraVisibility", valid=not reason)
  out = msg.helioraVisibility
  out.available = not reason
  out.fallbackReason = reason
  out.view = int(view)
  out.contrast = contrast
  return msg


def brightness(buf: Any) -> np.ndarray:
  return np.frombuffer(buf.data, np.uint8, count=buf.stride * buf.height).reshape(buf.height, buf.stride)[:, :buf.width]


def look(sm: Any, y: np.ndarray, tracker: VisibilityTracker, t: float) -> Any:
  calib = sm["extrinsicsCalibration"]
  if calib.calStatus != CALIBRATED or len(calib.rpyCalib) != 3 or not sm.seen["narrowRoadCameraState"]:
    tracker.reset()
    return make_message(View.good, reason="not calibrated")
  camera = DEVICE_CAMERAS[(str(sm["deviceState"].deviceType), str(sm["narrowRoadCameraState"].sensor))].narrow_road
  horizon = vp_from_ke(camera.intrinsics @ get_view_frame_from_calib_frame(*calib.rpyCalib, 0.0))
  contrast = horizon_contrast(y, horizon, camera.focal_length)
  if contrast is None:
    tracker.reset()
    return make_message(View.good, reason="the horizon is not in the picture")
  lead = sm["radarState"].leadOne
  view = tracker.update(contrast, sm["carState"].vEgo, lead.dRel if lead.present else math.inf, t)
  return make_message(view, contrast)


def main() -> None:
  if not PC:
    os.sched_setaffinity(0, CORES)  # at normal priority, so everything that drives goes first
  pm = messaging.PubMaster(["helioraVisibility"])
  sm = messaging.SubMaster(["extrinsicsCalibration", "deviceState", "narrowRoadCameraState", "carState", "radarState"])
  vipc = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  while not vipc.connect(False):
    time.sleep(0.1)

  tracker = VisibilityTracker()
  while True:
    time.sleep(1.0 / LOOK_HZ)
    buf = vipc.recv()
    sm.update(0)
    if buf is None:
      continue
    try:
      msg = look(sm, brightness(buf), tracker, time.monotonic())
    except Exception as e:  # a process that stops would disengage openpilot
      cloudlog.exception("visibility: look failed")
      tracker.reset()
      msg = make_message(View.good, reason=str(e))
    pm.send("helioraVisibility", msg)


if __name__ == "__main__":
  main()
