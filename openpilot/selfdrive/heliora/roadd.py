#!/usr/bin/env python3
"""Looks for the edges of the free road in the road camera and publishes helioraRoadEdges.

Without a compiled road model it stays alive and reports available=false, and the car drives as before.
"""
from __future__ import annotations

import time

import numpy as np

from openpilot.cereal import messaging
from openpilot.cereal.visionipc import VisionStreamType
from msgq.visionipc import VisionIpcClient
from openpilot.common.realtime import config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.common.transformations.camera import DEVICE_CAMERAS, get_view_frame_from_calib_frame, vp_from_ke
from openpilot.selfdrive.heliora.road_vision import DISTANCES, FOCAL, HEIGHT, HORIZON_ROW, WIDTH, RoadEdges, RoadNet, find_edges
from openpilot.selfdrive.heliora.speed_bump_vision import crop_road

FRAMES_PER_RUN = 10  # the camera runs at 20 Hz
MAX_FRAME_DROP = 5.0  # percent
BACKOFF_TIME = 30.0   # s, the driving model shares the GPU and always comes first


def make_message(edges: RoadEdges | None, reason: str = "", sof: int = 0, inference_ms: float = 0.0):
  msg = messaging.new_message("helioraRoadEdges", valid=edges is not None)
  out = msg.helioraRoadEdges
  out.available = edges is not None
  out.fallbackReason = reason
  out.timestampSof = sof
  out.inferenceMs = inference_ms
  if edges is not None:
    out.distances = DISTANCES.tolist()
    out.left = edges.left.tolist()
    out.right = edges.right.tolist()
  return msg


def main() -> None:
  config_realtime_process(7, 5)
  pm = messaging.PubMaster(["helioraRoadEdges"])
  sm = messaging.SubMaster(["extrinsicsCalibration", "deviceState", "narrowRoadCameraState", "modelV2"])
  net = RoadNet()
  if not net.available:
    cloudlog.warning(f"road edges: {net.fallback_reason}")
    while True:
      pm.send("helioraRoadEdges", make_message(None, net.fallback_reason))
      time.sleep(0.25)

  vipc = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  while not vipc.connect(False):
    time.sleep(0.1)

  last_frame = -FRAMES_PER_RUN
  resume_at = 0.0
  while True:
    buf = vipc.recv()
    if buf is None or 0 <= vipc.frame_id - last_frame < FRAMES_PER_RUN:
      continue
    last_frame = vipc.frame_id
    sm.update(0)
    if sm["modelV2"].frameDropPerc > MAX_FRAME_DROP:
      resume_at = time.monotonic() + BACKOFF_TIME
    if time.monotonic() < resume_at:
      pm.send("helioraRoadEdges", make_message(None, "driving model needs the GPU"))
      continue
    calib = sm["extrinsicsCalibration"]
    path = sm["modelV2"].position
    if len(calib.rpyCalib) != 3 or not len(calib.height) or not len(path.x) or not sm.seen["narrowRoadCameraState"]:
      pm.send("helioraRoadEdges", make_message(None, "not calibrated"))
      continue
    start = time.monotonic()
    camera = DEVICE_CAMERAS[(str(sm["deviceState"].deviceType), str(sm["narrowRoadCameraState"].sensor))].narrow_road
    horizon = vp_from_ke(camera.intrinsics @ get_view_frame_from_calib_frame(*calib.rpyCalib, 0.0))
    crop, _, _ = crop_road(buf, horizon, camera.focal_length, (WIDTH, HEIGHT), int(HORIZON_ROW), FOCAL)
    edges = find_edges(net.infer(crop), np.interp(DISTANCES, path.x, path.y), calib.height[0])
    pm.send("helioraRoadEdges", make_message(edges, sof=vipc.timestamp_sof, inference_ms=(time.monotonic() - start) * 1e3))


if __name__ == "__main__":
  main()
