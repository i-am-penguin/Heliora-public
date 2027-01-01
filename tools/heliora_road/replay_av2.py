#!/usr/bin/env python3
"""Closed-loop drives through recorded unmarked roads with the stock driving model, with and without KeepRight.

The camera images of an Argoverse 2 sensor log are redrawn from where the simulated car is, as if the ground were flat,
and the driving model steers it. Speed and route are those of the recorded human driver. The data is CC BY-NC-SA 4.0:
use it to check, and don't commit any of it. Only the needed files are streamed from the public bucket.

  python tools/heliora_road/replay_av2.py --model /tmp/driving_supercombo.onnx --start -1.5 val/de56b100-508b-3479-81fe-735349f8e8de
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import pickle
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.spatial.transform import Rotation

from openpilot.common.transformations.model import calib_from_medmodel, calib_from_sbigmodel
from openpilot.selfdrive.controls.lib.keep_right import KeepRight
from openpilot.selfdrive.heliora.road_vision import DISTANCES, FOCAL, HEIGHT, HORIZON_ROW, WIDTH, RoadNet, find_edges
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.parse_model_outputs import Parser

BUCKET = "https://argoverse.s3.amazonaws.com/"
CAMERAS = ("ring_front_center", "ring_front_left", "ring_front_right")
CAMERA_HEIGHT = 1.73   # m above the road
CAMERA_FORWARD = 1.64  # m ahead of the rear axle
HALF_CAR = 0.99
DT = 0.05
WARM_UP = 40           # frames on the recorded line, so that the model knows the road
SCAN_EVERY, SCAN_DELAY = 10, 10  # frames
LOST = 3.5             # m from the human's line, the model took another way


def fetch(path: str) -> bytes:
  return urllib.request.urlopen(BUCKET + path, timeout=60).read()


def rays(image_to_road: np.ndarray, width: int, height: int) -> np.ndarray:
  """Directions (1, right, down) of all pixels."""
  u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
  r = np.stack([u, v, np.ones_like(u)], axis=-1) @ image_to_road.T
  return r / r[..., :1]


ROAD_CAMERA = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.0]]) @ np.linalg.inv([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HORIZON_ROW], [0, 0, 1]])
NARROW_RAYS, WIDE_RAYS, ROAD_RAYS = rays(calib_from_medmodel, 512, 256), rays(calib_from_sbigmodel, 512, 256), rays(ROAD_CAMERA, WIDTH, HEIGHT)


class Log:
  def __init__(self, name: str) -> None:
    root = f"datasets/av2/sensor/{name}/"

    def table(path: str) -> pd.DataFrame:
      return pd.read_feather(io.BytesIO(fetch(root + path)))

    intrinsics = table("calibration/intrinsics.feather").set_index("sensor_name")
    mounts = table("calibration/egovehicle_SE3_sensor.feather").set_index("sensor_name")
    self.cameras = [(intrinsics.loc[c], Rotation.from_quat(mounts.loc[c, ["qx", "qy", "qz", "qw"]].astype(float)).as_matrix().T) for c in CAMERAS]
    self.folders = [f"{root}sensors/cameras/{c}/" for c in CAMERAS]
    listings = [fetch(f"?list-type=2&max-keys=1000&prefix={folder}").decode() for folder in self.folders]
    self.times = [np.array(sorted(int(t) for t in re.findall(r"/(\d+)\.jpg</Key>", listing))) for listing in listings]

    pose = table("city_SE3_egovehicle.feather").sort_values("timestamp_ns")
    t, clock = (self.times[0] - self.times[0][0]) * 1e-9, (pose.timestamp_ns.values - self.times[0][0]) * 1e-9
    yaw = np.unwrap(Rotation.from_quat(pose[["qx", "qy", "qz", "qw"]].values).as_euler("zyx")[:, 0])
    self.yaw = np.interp(t, clock, yaw)
    self.xy = np.column_stack([np.interp(t, clock, pose[k]) for k in ("tx_m", "ty_m")])
    self.speed = self._smooth(np.hypot(*np.gradient(self.xy, t, axis=0).T))
    self.curvature = -self._smooth(np.gradient(self.yaw, t)) / np.maximum(self.speed, 1.0)

    listing = fetch(f"?list-type=2&prefix={root}map/log_map_archive").decode()
    road_map = json.loads(fetch(re.findall(r"<Key>([^<]*\.json)</Key>", listing)[0]))
    self.drivable = [np.array([[p["x"], p["y"]] for p in area["area_boundary"]], np.float32).reshape(-1, 1, 2)
                     for area in road_map["drivable_areas"].values()]

  @staticmethod
  def _smooth(values: np.ndarray) -> np.ndarray:
    return np.convolve(np.pad(values, 5, "edge"), np.ones(11) / 11, "valid")

  def images(self, frame: int) -> list[np.ndarray]:
    t = self.times[0][frame]
    names = [f"{folder}{times[np.argmin(np.abs(times - t))]}.jpg" for folder, times in zip(self.folders, self.times, strict=True)]
    return [cv2.imdecode(np.frombuffer(fetch(name), np.uint8), cv2.IMREAD_REDUCED_COLOR_2) for name in names]

  def view(self, images: list[np.ndarray], view_rays: np.ndarray, offset: float, heading: float) -> np.ndarray:
    """What a camera sees that is offset m to the right of the recorded one and turned to the right by heading."""
    c, s = np.cos(heading), np.sin(heading)
    forward, right, down = view_rays[..., 0], view_rays[..., 1], view_rays[..., 2]
    r = np.stack([c * forward - s * right, -(s * forward + c * right + offset * np.maximum(down, 0.0) / CAMERA_HEIGHT), -down], axis=-1)
    out = np.zeros((*r.shape[:2], 3), np.uint8)
    empty = np.ones(r.shape[:2], bool)
    for image, (k, rotation) in zip(images, self.cameras, strict=True):
      p = r @ rotation.T
      z = np.maximum(p[..., 2], 1e-6)
      x, y = p[..., 0] / z, p[..., 1] / z
      r2 = x ** 2 + y ** 2
      bend = 1 + k.k1 * r2 + k.k2 * r2 ** 2 + k.k3 * r2 ** 3
      u, v = (k.fx_px * x * bend + k.cx_px) / 2, (k.fy_px * y * bend + k.cy_px) / 2
      use = empty & (p[..., 2] > 0.05) & (r2 < 1.2) & (u >= 0) & (v >= 0) & (u < image.shape[1] - 1) & (v < image.shape[0] - 1)
      out[use] = cv2.remap(image, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)[use]
      empty &= ~use
    return out

  def room(self, frame: int, offset: float, side: int) -> float:
    """From the car's center to the edge of the drivable area on the map, up to 12 m. The map knows no parked cars."""
    forward = np.array([np.cos(self.yaw[frame]), np.sin(self.yaw[frame])])
    right = np.array([forward[1], -forward[0]])
    start = self.xy[frame] + CAMERA_FORWARD * forward + offset * right
    for distance in np.arange(0.0, 12.0, 0.1):
      x, y = start + side * distance * right
      if all(cv2.pointPolygonTest(area, (float(x), float(y)), False) < 0 for area in self.drivable):
        return float(distance)
    return 12.0


def yuv(bgr: np.ndarray) -> np.ndarray:
  planes = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
  y = planes[:256]
  return np.stack([y[::2, ::2], y[1::2, ::2], y[::2, 1::2], y[1::2, 1::2], planes[256:320].reshape(128, 256), planes[320:].reshape(128, 256)])


class DrivingModel:
  STATES = ("state_img_q", "state_desire_q", "state_feat_q")

  def __init__(self, path: str, threads: int) -> None:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.log_severity_level = 3
    self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    self.slices = pickle.loads(base64.b64decode(self.session.get_modelmeta().custom_metadata_map["output_slices"]))
    shapes = {i.name: (i.shape, np.uint8 if "uint8" in i.type else np.float32) for i in self.session.get_inputs()}
    self.state = {name: np.zeros(*shapes[name]) for name in self.STATES}
    self.parser = Parser()

  def run(self, narrow: np.ndarray, wide: np.ndarray) -> dict[str, np.ndarray]:
    raw, *states = self.session.run(None, {
      "new_img": np.stack([yuv(narrow), yuv(wide)]), "desire": np.zeros(8, np.float32),
      "traffic_convention": np.array([[1, 0]], np.float32), "action_t": np.array([[0.2, 0.3]], np.float32), **self.state})
    self.state = dict(zip(self.STATES, states, strict=True))
    return self.parser.parse_outputs({name: raw[:, where].copy() for name, where in self.slices.items()})


def drive(log: Log, model: DrivingModel, net: RoadNet, start: float, enabled: bool) -> np.ndarray:
  """Rows of offset from the human's line, room to the right and left of the car, sideways speed and KeepRight's acceleration."""
  keep = KeepRight(DT)
  offset, heading, curvature = start, 0.0, float(log.curvature[0])
  desired = [curvature] * 3
  scans, rows = [], []
  with ThreadPoolExecutor(4) as pool:
    pending = {}
    for i, v in enumerate(log.speed):
      for j in range(i, min(i + 8, len(log.speed))):
        if j not in pending:
          pending[j] = pool.submit(log.images, j)
      images = pending.pop(i).result()
      out = model.run(log.view(images, NARROW_RAYS, offset, heading), log.view(images, WIDE_RAYS, offset, heading))
      plan = out["plan"][0]
      wanted = float(out["action"][0, 0]) / max(2.5, v) ** 2
      if enabled:
        while scans and scans[0][0] <= i:
          _, edges = scans.pop(0)
          keep.add_scan(DISTANCES, edges.left, edges.right, SCAN_DELAY * DT, v, curvature)
        if i % SCAN_EVERY == 0:
          scores = net.infer(log.view(images, ROAD_RAYS, offset, heading))
          scans.append((i + SCAN_DELAY, find_edges(scores, np.interp(DISTANCES, plan[:, 0], plan[:, 1]), CAMERA_HEIGHT)))
        lead = SimpleNamespace(prob=out["lead_prob"][0][0], x=out["lead"][0, 0, :, 0], y=out["lead"][0, 0, :, 1])
        seen = SimpleNamespace(position=SimpleNamespace(x=plan[:, 0], y=plan[:, 1]), laneLineProbs=out["lane_lines_prob"][0, 1::2],
                               leadsV3=[lead],
                               roadEdges=[SimpleNamespace(x=ModelConstants.X_IDXS, y=edge[:, 0]) for edge in out["road_edges"][0]],
                               roadEdgeStds=out["road_edges_stds"][0, :, 0, 0])
        wanted = keep.update(seen, True, wanted, curvature, v, i >= WARM_UP)
      if i < WARM_UP:
        curvature = float(log.curvature[i])
        desired.append(wanted)
        continue
      step = 2.5 / max(v, 1.0) ** 2 * DT
      desired.append(float(np.clip(wanted, desired[-1] - step, desired[-1] + step)))
      curvature += DT / 0.15 * (desired[-3] - curvature)
      heading += v * (curvature - log.curvature[i]) * DT
      offset += v * np.sin(heading) * DT
      if abs(offset) > LOST:
        break
      rows.append((offset, log.room(i, offset, 1) - HALF_CAR, log.room(i, offset, -1) - HALF_CAR, v * np.sin(heading), keep.lat_accel))
  return np.array(rows)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("logs", nargs="+", help="split/log id")
  parser.add_argument("--model", required=True, help="driving_supercombo.onnx, the real file and not the LFS pointer")
  parser.add_argument("--start", type=float, default=0.0, help="m to the right of the human's line")
  parser.add_argument("--threads", type=int, default=2)
  args = parser.parse_args()
  net = RoadNet(threads=args.threads)
  if not net.available:
    raise SystemExit(net.fallback_reason)
  for name in args.logs:
    log = Log(name)
    for enabled in (False, True):
      rows = drive(log, DrivingModel(args.model, args.threads), net, args.start, enabled)
      print(name, "after " if enabled else "before", json.dumps({
        "seconds": round(len(rows) * DT, 1), "offset_every_2s": rows[::40, 0].round(2).tolist(),
        "right_gap_min_median": [round(float(x), 2) for x in np.percentile(rows[:, 1], (5, 50))],
        "left_half_share": round(float(np.mean(rows[:, 1] > rows[:, 2])), 2),
        "max_sideways_speed": round(float(np.abs(rows[:, 3]).max()), 2)}), flush=True)


if __name__ == "__main__":
  main()
