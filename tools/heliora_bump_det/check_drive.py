#!/usr/bin/env python3
"""Run a bump model over recorded drives and count the slowdowns it would cause.

Uses the same crop, tracker and speed planner as the car. On drives without bumps every
slowdown is a false alarm. Each segment is a road camera video and its log:

  python tools/heliora_bump_det/check_drive.py --model bumps.onnx --segments 11.hevc:11.zst 12.hevc:12.zst
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from itertools import count
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from openpilot.common.transformations.camera import CameraConfig, _ar_ox_config, _neo_config, _os_config, get_view_frame_from_calib_frame, vp_from_ke
from openpilot.selfdrive.heliora.bumpd import FRAMES_PER_RUN
from openpilot.selfdrive.heliora.speed_bump_vision import BumpNet, crop_road, locate
from openpilot.selfdrive.heliora.speed_bumps import MAX_ROAD_SPEED, SpeedBumpPlanner
from openpilot.tools.lib.logreader import LogReader

CAMERA_DT = 0.05
CAMERAS = {c.narrow_road.width: c.narrow_road for c in (_neo_config, _ar_ox_config, _os_config)}


def camera_of(video: str) -> CameraConfig:
  """Logs from old devices do not name the camera, but every road camera has its own frame width."""
  probe = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", video]
  return CAMERAS[int(subprocess.check_output(probe, text=True).split()[0].strip(","))]


def frames(path: str, camera: CameraConfig, every: int = FRAMES_PER_RUN):
  """Every ``every``-th frame, in the camera's NV12 layout."""
  command = ["ffmpeg", "-loglevel", "error", "-threads", "1", "-i", path, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "nv12", "-"]
  size = camera.width * camera.height * 3 // 2
  with subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=size) as proc:
    assert proc.stdout is not None
    for index in count():
      data = proc.stdout.read(size)
      if len(data) < size:
        return
      if index % every == 0:
        yield SimpleNamespace(data=data, width=camera.width, height=camera.height, stride=camera.width, uv_offset=camera.width * camera.height)


def read_log(path: str) -> SimpleNamespace:
  out = SimpleNamespace(speed=[], rpy=[0.0, 0.0, 0.0], height=1.22, frame_t=[], path=[])
  for msg in LogReader(path):
    kind = msg.which()
    if kind == "carState":
      out.speed.append((msg.logMonoTime, msg.carState.vEgo))
    elif kind == "extrinsicsCalibration" and len(msg.extrinsicsCalibration.rpyCalib) == 3:
      out.rpy = list(msg.extrinsicsCalibration.rpyCalib)
      out.height = next(iter(msg.extrinsicsCalibration.height), 0.0) or out.height
    elif kind == "narrowRoadCameraState":
      out.frame_t.append(msg.logMonoTime)
    elif kind == "modelV2":
      out.path.append((msg.logMonoTime, (np.array(msg.modelV2.position.x), np.array(msg.modelV2.position.y))))
  return out


def horizon_of(log: SimpleNamespace, camera: CameraConfig) -> tuple[float, float]:
  return vp_from_ke(camera.intrinsics @ get_view_frame_from_calib_frame(*log.rpy, 0.0))


_net: BumpNet | None = None


def check(job: tuple[str, str, bool]) -> dict:
  """Drive through one segment. Slow or stopped stretches still run, so the tracker sees what it would in the car."""
  global _net
  model, segment, any_speed = job
  if _net is None:
    _net = BumpNet(model)
    if not _net.available:
      raise SystemExit(_net.fallback_reason)
  video, log_path = segment.split(":")
  camera, log = camera_of(video), read_log(log_path)
  horizon = horizon_of(log, camera)
  planner = SpeedBumpPlanner(CAMERA_DT * FRAMES_PER_RUN)
  row: dict = {"video": Path(video).stem, "frames": 0, "with_detection": 0, "meters": 0.0, "slowdowns": []}
  if not log.speed:
    return row
  speed_t, speed = np.array(log.speed).T
  path_t = [t for t, _ in log.path]
  slowing = False
  for i, buf in enumerate(frames(video, camera)):
    index = i * FRAMES_PER_RUN
    if index >= len(log.frame_t):
      break
    v_ego = float(np.interp(log.frame_t[index], speed_t, speed))
    if any_speed:
      v_ego = min(v_ego, MAX_ROAD_SPEED)
    elif v_ego > MAX_ROAD_SPEED or v_ego < 0.5:
      planner.update(v_ego, 0.0, [])
      continue
    crop, corner, step = crop_road(buf, horizon, camera.focal_length)
    bumps = locate(_net.infer(crop), corner, step, horizon, camera.focal_length, log.height)
    path = log.path[min(int(np.searchsorted(path_t, log.frame_t[index])), len(path_t) - 1)][1] if path_t else None
    limit = planner.update(v_ego, 0.0, bumps, path=path)
    row["frames"] += 1
    row["with_detection"] += bool(bumps)
    row["meters"] += v_ego * planner.dt
    if math.isfinite(limit) and not slowing:
      row["slowdowns"].append({"t": round(index * CAMERA_DT, 1), "kph": round(v_ego * 3.6), "distance": round(planner.tracker.distance or 0.0)})
    slowing = math.isfinite(limit)
  return row


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--model", required=True)
  parser.add_argument("--segments", nargs="+", required=True, metavar="VIDEO:LOG")
  parser.add_argument("--any-speed", action="store_true", help="also count detections above 80 km/h, where the car ignores them")
  parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
  parser.add_argument("--json", type=Path)
  args = parser.parse_args()

  with Pool(args.workers) as pool:
    rows = pool.map(check, [(args.model, s, args.any_speed) for s in args.segments], chunksize=1)
  for row in rows:
    for s in row["slowdowns"]:
      print(f"slowdown in {row['video']} at {s['t']} s, {s['kph']} km/h, {s['distance']} m ahead")
  total = {k: sum(r[k] for r in rows) for k in ("frames", "with_detection", "meters")}
  minutes, slowdowns = total["frames"] * CAMERA_DT * FRAMES_PER_RUN / 60, sum(len(r["slowdowns"]) for r in rows)
  print(f"{minutes:.1f} min and {total['meters'] / 1000:.1f} km checked, "
        + f"detections in {total['with_detection']} of {total['frames']} frames, {slowdowns} slowdowns")
  if args.json:
    args.json.write_text(json.dumps(rows, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
