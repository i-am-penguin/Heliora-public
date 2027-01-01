#!/usr/bin/env python3
"""Looks for speed bumps in the road camera 4 times a second and publishes helioraSpeedBumps.

Without a trained model it stays alive and reports available=false, and the planner drives as before.
"""
from __future__ import annotations

import time

from openpilot.cereal import messaging
from openpilot.cereal.visionipc import VisionStreamType
from msgq.visionipc import VisionIpcClient
from openpilot.common.realtime import config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.common.transformations.camera import DEVICE_CAMERAS, get_view_frame_from_calib_frame, vp_from_ke
from openpilot.selfdrive.heliora.speed_bump_vision import BumpNet, SeenBump, crop_road, locate

FRAMES_PER_RUN = 5  # the camera runs at 20 Hz, and the CPU is shared with the other detectors


def make_message(bumps: list[SeenBump] | None, reason: str = "", sof: int = 0, inference_ms: float = 0.0):
  msg = messaging.new_message("helioraSpeedBumps", valid=bumps is not None)
  out = msg.helioraSpeedBumps
  out.available = bumps is not None
  out.fallbackReason = reason
  out.timestampSof = sof
  out.inferenceMs = inference_ms
  out.bumps = [{"distance": b.distance, "yLeft": b.y_left, "yRight": b.y_right, "prob": b.prob} for b in bumps or []]
  return msg


def main() -> None:
  config_realtime_process(7, 5)
  pm = messaging.PubMaster(["helioraSpeedBumps"])
  sm = messaging.SubMaster(["extrinsicsCalibration", "deviceState", "narrowRoadCameraState"])
  net = BumpNet()
  if not net.available:
    cloudlog.warning(f"speed bumps: {net.fallback_reason}")
    while True:
      pm.send("helioraSpeedBumps", make_message(None, net.fallback_reason))
      time.sleep(0.2)

  vipc = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  while not vipc.connect(False):
    time.sleep(0.1)

  last_frame = -FRAMES_PER_RUN
  while True:
    buf = vipc.recv()
    if buf is None or 0 <= vipc.frame_id - last_frame < FRAMES_PER_RUN:
      continue
    last_frame = vipc.frame_id
    sm.update(0)
    calib = sm["extrinsicsCalibration"]
    if len(calib.rpyCalib) != 3 or not len(calib.height) or not sm.seen["narrowRoadCameraState"]:
      pm.send("helioraSpeedBumps", make_message(None, "not calibrated"))
      continue
    start = time.monotonic()
    camera = DEVICE_CAMERAS[(str(sm["deviceState"].deviceType), str(sm["narrowRoadCameraState"].sensor))].narrow_road
    horizon = vp_from_ke(camera.intrinsics @ get_view_frame_from_calib_frame(*calib.rpyCalib, 0.0))
    crop, corner, step = crop_road(buf, horizon, camera.focal_length)
    bumps = locate(net.infer(crop), corner, step, horizon, camera.focal_length, calib.height[0])
    pm.send("helioraSpeedBumps", make_message(bumps, sof=vipc.timestamp_sof, inference_ms=(time.monotonic() - start) * 1e3))


if __name__ == "__main__":
  main()
