#!/usr/bin/env python3
"""Road-camera light/stop classifier. Publishes vision params for FSD fusion."""
from __future__ import annotations

import time

from openpilot.selfdrive.heliora.light_vision import DETECT_HZ, LightVision
from openpilot.selfdrive.heliora.uae_signd import nv12_to_rgb


def main() -> None:
  from openpilot.cereal.visionipc import VisionStreamType
  from msgq.visionipc import VisionIpcClient
  from openpilot.common.params import Params
  from openpilot.common.realtime import config_realtime_process
  from openpilot.common.swaglog import cloudlog

  config_realtime_process(7, 5)
  params = Params()
  if not params.get_bool("HelioraVisionLights"):
    cloudlog.info("Heliora vision lights OFF; exiting")
    return

  vision = LightVision()
  if not vision.ready:
    cloudlog.warning("Heliora light vision: ONNX missing or onnxruntime unavailable")

  vipc = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  while not vipc.connect(False):
    wide = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, True)
    if wide.connect(False):
      vipc = wide
      break
    time.sleep(0.1)

  last_run = 0.0
  while True:
    buf = vipc.recv()
    if buf is None:
      continue
    now = time.monotonic()
    if not (vision.due() if vision.ready else now - last_run >= 1.0 / DETECT_HZ):
      continue
    last_run = now
    light, stop, give, conf = 0, False, False, 0.0
    if vision.ready:
      try:
        seen = vision.infer(nv12_to_rgb(buf))
        light, stop, give, conf = seen.traffic_light, seen.stop_sign, seen.give_way, seen.confidence
      except Exception:
        cloudlog.exception("Heliora light vision inference failed")
    params.put("HelioraVisionTrafficLight", int(light))
    params.put_bool("HelioraVisionStopSign", bool(stop))
    params.put_bool("HelioraVisionGiveWay", bool(give))
    params.put("HelioraVisionLightConf", float(conf))


if __name__ == "__main__":
  main()
