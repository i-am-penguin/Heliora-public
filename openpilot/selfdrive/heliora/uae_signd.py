#!/usr/bin/env python3
"""Heliora UAE sign detector daemon.

Runs the ONNX UAE sign detector on the road camera, fuses CAN + camera + OSM
speed limits, and publishes HelioraUAEFusedLimitKph. The process is started
only when HelioraUAESignDetector is enabled (default OFF).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from openpilot.selfdrive.heliora.uae_osm import UAEMapIndex
from openpilot.selfdrive.heliora.uae_signs import DETECT_HZ, SpeedLimitFusion, UAESignDetector

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "heliora_uae_signs.onnx"
DEFAULT_DIGIT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "heliora_uae_speed_digits.onnx"
DEFAULT_INPUT_SIZE = 416


def detector_enabled(heliora_uae: bool, sign_detector: bool, camera_signs: bool = True) -> bool:
  """Detector runs only when the master UAE switch and the opt-in detector param are on."""
  return bool(heliora_uae) and bool(sign_detector) and bool(camera_signs)


def nv12_to_rgb(buf) -> np.ndarray:
  """Convert a VisionIPC NV12 buffer to HxWx3 RGB uint8."""
  uv_height = ((buf.height // 2) + 15) // 16 * 16
  uv_plane_size = buf.stride * uv_height
  y = np.array(buf.data[:buf.uv_offset], dtype=np.uint8).reshape((-1, buf.stride))[:buf.height, :buf.width]
  uv_data = buf.data[buf.uv_offset:buf.uv_offset + uv_plane_size]
  u = np.array(uv_data[::2], dtype=np.uint8).reshape((-1, buf.stride // 2))[:buf.height // 2, :buf.width // 2]
  v = np.array(uv_data[1::2], dtype=np.uint8).reshape((-1, buf.stride // 2))[:buf.height // 2, :buf.width // 2]
  ul = np.repeat(np.repeat(u, 2).reshape(u.shape[0], y.shape[1]), 2, axis=0).reshape(y.shape)
  vl = np.repeat(np.repeat(v, 2).reshape(v.shape[0], y.shape[1]), 2, axis=0).reshape(y.shape)
  yuv = np.dstack((y, ul, vl)).astype(np.int16)
  yuv[:, :, 1:] -= 128
  m = np.array([
    [1.00000, 1.00000, 1.00000],
    [0.00000, -0.39465, 2.03211],
    [1.13983, -0.58060, 0.00000],
  ])
  return np.dot(yuv, m).clip(0, 255).astype(np.uint8)


def map_limit_kph(osm: UAEMapIndex, lat: float, lon: float) -> float:
  ctx = osm.query(lat, lon)
  candidates = [v for v in (ctx.corridor_speed_limit_kph, ctx.tunnel_speed_limit_kph,
                            ctx.school_zone_limit_kph if ctx.in_school_zone else 0.0) if v and v > 0.0]
  return float(min(candidates)) if candidates else 0.0


def load_detector(model_path: Path | None = None) -> UAESignDetector:
  path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
  digit = DEFAULT_DIGIT_MODEL_PATH if DEFAULT_DIGIT_MODEL_PATH.exists() else None
  return UAESignDetector(
    model_path=path, input_size=DEFAULT_INPUT_SIZE, conf_threshold=0.45, digit_model_path=digit,
  )


def main() -> None:
  from openpilot.cereal import messaging
  from openpilot.cereal.visionipc import VisionStreamType
  from msgq.visionipc import VisionIpcClient
  from openpilot.common.params import Params
  from openpilot.common.realtime import config_realtime_process
  from openpilot.common.swaglog import cloudlog

  config_realtime_process(7, 5)
  params = Params()
  if not detector_enabled(
    params.get_bool("HelioraUAE"),
    params.get_bool("HelioraUAESignDetector"),
    params.get_bool("HelioraUAECameraSigns"),
  ):
    cloudlog.info("Heliora UAE sign detector is OFF; exiting")
    return

  detector = load_detector()
  if not detector.ready:
    cloudlog.warning("Heliora UAE sign detector: ONNX model missing or onnxruntime unavailable")
  fusion = SpeedLimitFusion()
  osm = UAEMapIndex.load()
  sm = messaging.SubMaster(["carState", "gpsLocation"])

  vipc = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  while not vipc.connect(False):
    # comma four may expose only the wide road stream
    if vipc.connect(False):
      break
    wide = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, True)
    if wide.connect(False):
      vipc = wide
      break
    time.sleep(0.1)

  last_run = 0.0
  published = None
  while True:
    buf = vipc.recv()
    if buf is None:
      continue
    now = time.monotonic()
    if not (detector.due() if detector.ready else now - last_run >= 1.0 / DETECT_HZ):
      continue
    last_run = now
    sm.update(0)

    detections = []
    if detector.ready:
      try:
        rgb = nv12_to_rgb(buf)
        detections = detector.detect(rgb, timestamp_s=now)
      except Exception:
        cloudlog.exception("Heliora UAE sign detector inference failed")
        detections = []

    can_lim = 0.0
    try:
      can_lim = float(params.get("HelioraUAESpeedLimitKph", return_default=True) or 0)
    except Exception:
      can_lim = 0.0

    map_lim = 0.0
    try:
      gps = sm["gpsLocation"]
      map_lim = map_limit_kph(osm, float(gps.latitude), float(gps.longitude))
    except Exception:
      map_lim = 0.0

    fused = fusion.update(now, can_limit_kph=can_lim, detections=detections, map_limit_kph=map_lim)
    limit_int = int(round(fused.limit_kph)) if fused.limit_kph > 0.0 else 0
    if limit_int != published:
      params.put("HelioraUAEFusedLimitKph", limit_int)
      published = limit_int
    context = []
    if fused.stop_detected:
      context.append("stop")
    if fused.give_way_detected:
      context.append("give_way")
    if fused.no_overtaking_detected:
      context.append("no_overtaking")
    if fused.roundabout_ahead_detected:
      context.append("roundabout_ahead")
    if fused.school_zone_detected:
      context.append("school_zone")
    params.put("HelioraUAESignContext", ",".join(context))


if __name__ == "__main__":
  main()
