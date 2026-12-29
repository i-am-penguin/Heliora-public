#!/usr/bin/env python3
"""Run a bump model over recorded drives and count the slowdowns it would cause.

Uses the same crop, tracker and speed planner as the car. On drives without bumps every
slowdown is a false alarm. Segments are given in order as a road camera video and its log:

  python tools/heliora_bump_det/check_drive.py --model bumps.onnx --segments 11.hevc:11.zst 12.hevc:12.zst
"""
from __future__ import annotations

import argparse
import math
import subprocess
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS, get_view_frame_from_calib_frame, vp_from_ke
from openpilot.selfdrive.heliora.bumpd import FRAMES_PER_RUN
from openpilot.selfdrive.heliora.speed_bump_vision import BumpNet, crop_road, locate
from openpilot.selfdrive.heliora.speed_bumps import MAX_ROAD_SPEED, SpeedBumpPlanner
from openpilot.tools.lib.logreader import LogReader

CAMERA_DT = 0.05


def frames(path: str, width: int, height: int):
  """Every FRAMES_PER_RUN-th frame, in the camera's NV12 layout."""
  command = ["ffmpeg", "-loglevel", "error", "-i", path, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "nv12", "-"]
  size = width * height * 3 // 2
  with subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=size) as proc:
    assert proc.stdout is not None
    for index in count():
      data = proc.stdout.read(size)
      if len(data) < size:
        return
      if index % FRAMES_PER_RUN == 0:
        yield SimpleNamespace(data=data, width=width, height=height, stride=width, uv_offset=width * height)


def read_log(path: str) -> SimpleNamespace:
  out = SimpleNamespace(speed=[], calib=None, device=None, sensor=None, frame_t=[], path=[])
  for msg in LogReader(path):
    kind = msg.which()
    if kind == "carState":
      out.speed.append((msg.logMonoTime, msg.carState.vEgo))
    elif kind in ("extrinsicsCalibration", "liveCalibration") and len(getattr(msg, kind).rpyCalib) == 3:
      calib = getattr(msg, kind)
      out.calib = (list(calib.rpyCalib), calib.height[0] if len(calib.height) else 1.22)
    elif kind == "deviceState":
      out.device = str(msg.deviceState.deviceType)
    elif kind in ("narrowRoadCameraState", "roadCameraState"):
      state = getattr(msg, kind)
      out.sensor = str(state.sensor)
      out.frame_t.append(state.timestampSof)
    elif kind == "modelV2":
      out.path.append((np.array(msg.modelV2.position.x), np.array(msg.modelV2.position.y)))
  return out


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--model", type=Path, required=True)
  parser.add_argument("--segments", nargs="+", required=True, metavar="VIDEO:LOG")
  parser.add_argument("--any-speed", action="store_true", help="also count detections above 80 km/h, where the car ignores them")
  args = parser.parse_args()

  net = BumpNet(args.model)
  if not net.available:
    raise SystemExit(net.fallback_reason)
  planner = SpeedBumpPlanner(CAMERA_DT * FRAMES_PER_RUN)
  slowdowns = checked = with_detection = 0
  meters = 0.0
  slowing = False
  for segment in args.segments:
    video, log_path = segment.split(":")
    log = read_log(log_path)
    camera = DEVICE_CAMERAS[(log.device, log.sensor)].narrow_road
    rpy, height = log.calib
    horizon = vp_from_ke(camera.intrinsics @ get_view_frame_from_calib_frame(*rpy, 0.0))
    speed_t, speed = np.array(log.speed).T
    for i, buf in enumerate(frames(video, camera.width, camera.height)):
      index = i * FRAMES_PER_RUN
      if index >= min(len(log.frame_t), len(log.path)):
        break
      v_ego = float(np.interp(log.frame_t[index], speed_t, speed))
      if args.any_speed:
        v_ego = min(v_ego, MAX_ROAD_SPEED)
      elif v_ego > MAX_ROAD_SPEED or v_ego < 0.5:
        planner.update(v_ego, 0.0, [])
        continue
      crop, corner, step = crop_road(buf, horizon, camera.focal_length)
      bumps = locate(net.infer(crop), corner, step, horizon, camera.focal_length, height)
      limit = planner.update(v_ego, 0.0, bumps, path=log.path[index])
      checked += 1
      with_detection += bool(bumps)
      meters += v_ego * planner.dt
      if math.isfinite(limit) and not slowing:
        slowdowns += 1
        print(f"slowdown in {video} at {index * CAMERA_DT:.1f} s, {v_ego * 3.6:.0f} km/h, {planner.tracker.distance or 0.0:.0f} m ahead")
      slowing = math.isfinite(limit)
  print(f"{checked * planner.dt / 60:.1f} min and {meters / 1000:.1f} km checked, detections in {with_detection} of {checked} frames, "
        f"{slowdowns} slowdowns")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
