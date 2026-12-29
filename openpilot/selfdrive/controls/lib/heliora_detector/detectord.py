#!/usr/bin/env python3
"""On-device Heliora detector daemon.

Runs YOLOX-Nano (Apache-2.0) on comma road and wide cameras, estimates
distance/velocity with camera geometry, and publishes helioraObjectTracks.

If the model, runtime, or cameras are missing, the daemon stays alive and
publishes available=false so the longitudinal overlay falls back to
radarState / modelV2 vehicle leads only.
"""
from __future__ import annotations

import time

import numpy as np

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper, config_realtime_process, Priority
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.controls.lib.heliora_detector.geometry import (
  ROAD_FOV_DEG,
  WIDE_FOV_DEG,
  box_to_range_bearing,
)
from openpilot.selfdrive.controls.lib.heliora_detector.tracker import ObjectTracker, wide_camera_turn
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import YoloxNano

CLASS_TO_CAPNP = {"pedestrian": "pedestrian", "cyclist": "cyclist", "vehicle": "vehicle", "animal": "animal"}
CAM_TO_CAPNP = {"road": "road", "wideRoad": "wideRoad"}


def _try_vision_client():
  try:
    from msgq.visionipc import VisionIpcClient
    from openpilot.cereal.visionipc import VisionStreamType
    return VisionIpcClient, VisionStreamType
  except Exception:
    return None, None


def _frame_to_bgr(buf, width: int, height: int) -> np.ndarray | None:
  if buf is None or width <= 0 or height <= 0:
    return None
  arr = np.frombuffer(buf, dtype=np.uint8)
  # VisionIPC NV12: Y plane + interleaved UV. Convert with a cheap nearest path.
  expected = width * height * 3 // 2
  if arr.size < expected:
    if arr.size >= width * height * 3:
      return arr[:width * height * 3].reshape((height, width, 3))
    return None
  y = arr[:width * height].reshape((height, width)).astype(np.float32)
  uv = arr[width * height:expected].reshape((height // 2, width))
  u = uv[:, 0::2].repeat(2, axis=0).repeat(2, axis=1).astype(np.float32) - 128.0
  v = uv[:, 1::2].repeat(2, axis=0).repeat(2, axis=1).astype(np.float32) - 128.0
  r = np.clip(y + 1.402 * v, 0, 255)
  g = np.clip(y - 0.344 * u - 0.714 * v, 0, 255)
  b = np.clip(y + 1.772 * u, 0, 255)
  return np.stack([b, g, r], axis=-1).astype(np.uint8)


def _publish(pm, available: bool, reason: str, inference_ms: float, tracks, model_name: str) -> None:
  msg = messaging.new_message("helioraObjectTracks")
  out = msg.helioraObjectTracks
  out.available = bool(available)
  out.modelName = model_name
  out.modelLicense = "Apache-2.0"
  out.inferenceMs = float(inference_ms)
  out.fallbackReason = reason
  out.frameAgeMs = 0.0
  out.init("tracks", len(tracks))
  for i, tr in enumerate(tracks):
    t = out.tracks[i]
    t.trackId = int(tr.track_id)
    setattr(t, "class", CLASS_TO_CAPNP.get(tr.cls, "unknown"))  # a Python keyword, and capnp has no class_ alias
    t.dRel = float(tr.d_rel)
    t.yRel = float(tr.y_rel)
    t.vLead = float(tr.v_lead)
    t.vLat = float(tr.v_lat)
    t.dRelStd = 0.08 * max(1.0, tr.d_rel)
    t.yRelStd = 0.15
    t.prob = float(tr.prob)
    t.sourceCamera = CAM_TO_CAPNP.get(tr.source_camera, "unknown")
    t.occluded = False
  pm.send("helioraObjectTracks", msg)


def main() -> None:
  config_realtime_process(6, Priority.CTRL_LOW)
  params = Params()
  pm = messaging.PubMaster(["helioraObjectTracks"])
  sm = messaging.SubMaster(["carState", "extrinsicsCalibration"])
  model = YoloxNano()
  tracker = ObjectTracker()
  VisionIpcClient, VisionStreamType = _try_vision_client()
  clients = {}
  if VisionIpcClient is not None:
    try:
      clients["road"] = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
      clients["wideRoad"] = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, True)
    except Exception as exc:
      cloudlog.warning(f"heliora detectord VisionIPC unavailable: {exc}")
      clients = {}

  rk = Ratekeeper(10.0, print_delay_threshold=None)
  last_t = time.monotonic()
  frame_count = 0

  while True:
    sm.update(0)
    enabled = False
    try:
      enabled = params.get_bool("HelioraObjectDetector") or params.get_bool("HelioraLongitudinalSafety")
    except Exception:
      enabled = False

    if not enabled:
      _publish(pm, False, "HelioraObjectDetector/HelioraLongitudinalSafety off", 0.0, [], "yolox-nano")
      rk.keep_time()
      continue

    if not model.available:
      _publish(pm, False, model.fallback_reason or "detector unavailable", 0.0, [], "yolox-nano")
      rk.keep_time()
      continue

    v_ego = float(sm["carState"].vEgo) if sm.seen["carState"] else 0.0
    cam_name = "wideRoad" if wide_camera_turn(frame_count, v_ego) else "road"
    frame_count += 1
    client = clients.get(cam_name)
    frame = None
    width = height = 0
    if client is not None:
      try:
        if not client.is_connected():
          client.connect(True)
        buf = client.recv()
        if buf is not None:
          width, height = int(client.width), int(client.height)
          frame = _frame_to_bgr(buf.data if hasattr(buf, "data") else buf, width, height)
      except Exception as exc:
        cloudlog.warning(f"heliora detectord camera {cam_name} failed: {exc}")

    if frame is None:
      _publish(pm, False, "camera frame unavailable", 0.0, [], "yolox-nano")
      rk.keep_time()
      continue

    t0 = time.monotonic()
    dets = model.infer(frame)
    inference_ms = (time.monotonic() - t0) * 1000.0
    height_m = 1.22
    pitch = 0.0
    if sm.seen["extrinsicsCalibration"]:
      calib = sm["extrinsicsCalibration"]
      if len(calib.height):
        height_m = float(calib.height[0])
      if len(calib.rpyCalib) >= 2:
        pitch = float(calib.rpyCalib[1])
    fov = WIDE_FOV_DEG if cam_name == "wideRoad" else ROAD_FOV_DEG
    ranged = []
    for det in dets:
      d_rel, y_rel = box_to_range_bearing(det.box, width, height, fov, height_m, pitch)
      ranged.append((det, d_rel, y_rel))
    now = time.monotonic()
    dt = max(0.05, now - last_t)
    last_t = now
    tracks = tracker.update(ranged, dt, v_ego, source_camera=cam_name)
    _publish(pm, True, "", inference_ms, tracks, "yolox-nano")
    rk.keep_time()


if __name__ == "__main__":
  main()
