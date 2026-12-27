"""Build openpilot-style training/eval samples from TeslaCam sessions.

Output per session (see README.md "Sample format"):
  <session_id>.npz          arrays, one row per kept front-camera frame
  <session_id>.index.csv    per-sample metadata + filtering flags
  <session_id>.telemetry.*  per-frame SEI telemetry

The arrays match training/data/comma2k19.py::SegmentSample on the training/pipeline branch:
  new_img [N, 2, 6, 128, 256] uint8   slot 0 = front warped to the medmodel frame,
                                      slot 1 = front warped to the sbigmodel (wide) frame
  desire [N, 8] float32               one-hot lane-change desire from the blinkers
  traffic_convention [N, 1, 2] float32
  action_t [N, 1, 2] float32
  target_plan [N, 33, 15] float32     pos3 vel3 acc3 euler3 orient_rate3, ego frame (+x fwd, +y right, +z down)
  target_action [N, 2] float32        desired_lat_accel, desired_long_accel
  v_ego [N] float32
"""
from __future__ import annotations

import json
import tempfile
import zipfile
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from training.teslacam.ingest import CAMERAS, SIDE_CAMERAS, ClipGroup
from training.teslacam.sei import extract_sei_track
from training.teslacam.telemetry import session_telemetry, write_table

IDX_N = 33
T_IDXS = np.array([10.0 * ((i / 32.0) ** 2) for i in range(IDX_N)], dtype=np.float64)
PLAN_WIDTH = 15
DESIRE_LEN = 8
MODEL_W, MODEL_H = 512, 256

# openpilot model frames (openpilot/common/transformations/model.py)
MEDMODEL_FL, MEDMODEL_CY = 910.0, 47.6
SBIGMODEL_FL = 455.0
SBIGMODEL_CY = 0.5 * (256 + MEDMODEL_CY)

# device frame: x forward, y right, z down; view frame: x right, y down, z forward
VIEW_FROM_DEVICE = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])

# Tesla Model Y (opendbc/car/tesla/values.py)
MODEL_Y_WHEELBASE_M = 2.890
MODEL_Y_STEER_RATIO = 12.0

# HW4 front ("main") camera horizontal FOV is reported as ~100 deg; used only as a prior.
TESLA_FRONT_HFOV_DEG = 100.0
DEFAULT_ORIGIN = (25.2048, 55.2708)  # Dubai, used only to place pose-less trajectories on the globe


def medmodel_intrinsics() -> np.ndarray:
  return np.array([[MEDMODEL_FL, 0, MODEL_W / 2], [0, MEDMODEL_FL, MEDMODEL_CY], [0, 0, 1.]])


def sbigmodel_intrinsics() -> np.ndarray:
  return np.array([[SBIGMODEL_FL, 0, MODEL_W / 2], [0, SBIGMODEL_FL, SBIGMODEL_CY], [0, 0, 1.]])


def rot_from_euler(e) -> np.ndarray:
  r, p, y = e
  cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
  Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
  Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
  Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
  return Rz @ Ry @ Rx


@dataclass
class CameraModel:
  """Pinhole intrinsics of a Tesla camera at its recorded resolution."""
  width: int
  height: int
  fx: float
  fy: float
  cx: float
  cy: float
  device_from_calib_euler: tuple[float, float, float] = (0.0, 0.0, 0.0)

  @classmethod
  def from_hfov(cls, width: int, height: int, hfov_deg: float, **kw) -> "CameraModel":
    f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    return cls(width, height, float(f), float(f), width / 2, height / 2, **kw)

  @property
  def K(self) -> np.ndarray:
    return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.]])


def warp_matrix(cam: CameraModel, wide: bool) -> np.ndarray:
  """Homography mapping model-frame pixels to Tesla camera pixels (openpilot convention)."""
  model_K = sbigmodel_intrinsics() if wide else medmodel_intrinsics()
  device_from_view = VIEW_FROM_DEVICE.T
  calib_from_model = device_from_view @ np.linalg.inv(model_K)
  device_from_calib = rot_from_euler(cam.device_from_calib_euler)
  camera_from_calib = cam.K @ VIEW_FROM_DEVICE @ device_from_calib
  return camera_from_calib @ calib_from_model


def yuv420p_to_openpilot_6ch(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
  out = np.empty((6, 128, 256), dtype=np.uint8)
  out[0] = y[0::2, 0::2]
  out[1] = y[1::2, 0::2]
  out[2] = y[0::2, 1::2]
  out[3] = y[1::2, 1::2]
  out[4] = u
  out[5] = v
  return out


def bgr_to_6ch(img: np.ndarray) -> np.ndarray:
  yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420)  # (H*3/2, W): Y plane then U, V quarter planes
  y = yuv[:MODEL_H]
  u = yuv[MODEL_H:MODEL_H + MODEL_H // 4].reshape(MODEL_H // 2, MODEL_W // 2)
  v = yuv[MODEL_H + MODEL_H // 4:].reshape(MODEL_H // 2, MODEL_W // 2)
  return yuv420p_to_openpilot_6ch(y, u, v)


def iter_decoded_frames(path: str | Path, width: int, height: int):
  """Yield BGR frames in presentation order via ffmpeg."""
  cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
  proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
  nbytes = width * height * 3
  try:
    while True:
      buf = proc.stdout.read(nbytes)
      if len(buf) < nbytes:
        break
      yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
  finally:
    proc.stdout.close()
    proc.wait()


# --------------------------------------------------------------------------- ego motion
def integrate_bicycle(t: np.ndarray, v: np.ndarray, steer_wheel_deg: np.ndarray, wheelbase: float,
                      steer_ratio: float, steer_sign_left_positive: bool = True) -> tuple[np.ndarray, np.ndarray]:
  """Integrate speed + steering into an SE(2) trajectory. Returns positions [N,2] (x fwd, y right) and yaw [N] (right positive)."""
  road_wheel = np.radians(steer_wheel_deg / steer_ratio)
  yaw_rate_left = v * np.tan(road_wheel) / wheelbase
  yaw_rate = -yaw_rate_left if steer_sign_left_positive else yaw_rate_left
  n = len(t)
  x = np.zeros(n)
  y = np.zeros(n)
  yaw = np.zeros(n)
  for i in range(1, n):
    dt = t[i] - t[i - 1]
    w_mid = 0.5 * (yaw_rate[i] + yaw_rate[i - 1])
    v_mid = 0.5 * (v[i] + v[i - 1])
    yaw_mid = yaw[i - 1] + 0.5 * w_mid * dt
    x[i] = x[i - 1] + v_mid * dt * np.cos(yaw_mid)
    y[i] = y[i - 1] + v_mid * dt * np.sin(yaw_mid)
    yaw[i] = yaw[i - 1] + w_mid * dt
  return np.stack([x, y], axis=1), yaw


def gps_to_local(lat: np.ndarray, lon: np.ndarray, heading_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Equirectangular projection to local east/north metres, plus heading (deg clockwise from north) -> yaw."""
  lat0 = np.nanmedian(lat)
  R = 6378137.0
  north = np.radians(lat - lat0) * R
  east = np.radians(lon - np.nanmedian(lon)) * R * np.cos(np.radians(lat0))
  return np.stack([east, north], axis=1), np.radians(heading_deg)


def gps_trajectory_ego_consistent(en: np.ndarray, t: np.ndarray, v: np.ndarray) -> bool:
  if np.isnan(en).any() or len(en) < 10:
    return False
  dist = np.linalg.norm(np.diff(en, axis=0), axis=1)
  dt = np.diff(t)
  gps_speed = dist / np.maximum(dt, 1e-3)
  v_mid = 0.5 * (v[1:] + v[:-1])
  moving = v_mid > 3.0
  if moving.sum() < 10:
    return False
  ratio = np.median(gps_speed[moving] / v_mid[moving])
  return 0.7 < ratio < 1.3


def detect_steer_sign_left_positive(steer: np.ndarray, heading_deg: np.ndarray | None, t: np.ndarray,
                                    v: np.ndarray) -> tuple[bool, str]:
  """Use GPS heading (clockwise positive = turning right) to learn the SEI steering sign."""
  if heading_deg is None or np.isnan(heading_deg).all():
    return True, "default_left_positive"
  h = np.unwrap(np.radians(pd.Series(heading_deg).interpolate(limit_direction="both").to_numpy()))
  hrate = np.gradient(h, t)
  m = (v > 3.0) & (np.abs(steer) > 5.0) & np.isfinite(hrate)
  if m.sum() < 30 or np.std(steer[m]) < 1e-3:
    return True, "default_left_positive"
  c = np.corrcoef(steer[m], hrate[m])[0, 1]
  if abs(c) < 0.3:
    return True, "default_left_positive"
  # positive steer with negative (left-turn) heading rate => positive = left
  return bool(c < 0), f"gps_heading_corr={c:.2f}"


def build_plan_targets(t: np.ndarray, pos: np.ndarray, yaw: np.ndarray, v: np.ndarray, i: int,
                       action_t: tuple[float, float] = (0.2, 0.2)):
  """33-point future plan in the ego frame at sample i. None if < 10 s of future remains."""
  t0 = t[i]
  if t[-1] - t0 < T_IDXS[-1] - 1e-6:
    return None
  tt = t0 + T_IDXS
  px = np.interp(tt, t, pos[:, 0])
  py = np.interp(tt, t, pos[:, 1])
  yw = np.interp(tt, t, np.unwrap(yaw))
  dx, dy = px - pos[i, 0], py - pos[i, 1]
  c, s = np.cos(yaw[i]), np.sin(yaw[i])
  x_loc = c * dx + s * dy
  y_loc = -s * dx + c * dy
  yaw_loc = yw - yaw[i]
  vv = np.interp(tt, t, v)
  vx = vv * np.cos(yaw_loc)
  vy = vv * np.sin(yaw_loc)
  ax = np.gradient(vx, T_IDXS, edge_order=1)
  ay = np.gradient(vy, T_IDXS, edge_order=1)
  yaw_rate = np.gradient(yaw_loc, T_IDXS, edge_order=1)
  z = np.zeros_like(tt)
  plan = np.stack([
    x_loc, y_loc, z,
    vx, vy, z,
    np.clip(ax, -10, 10), np.clip(ay, -10, 10), z,
    z, z, yaw_loc,
    z, z, np.clip(yaw_rate, -2, 2),
  ], axis=1).astype(np.float32)
  lat_t, lon_t = action_t
  lat_acc = float(np.interp(lat_t, T_IDXS, vv * yaw_rate))
  lon_acc = float(np.interp(lon_t, T_IDXS, ax))
  action = np.array([np.clip(lat_acc, -5, 5), np.clip(lon_acc, -6, 4)], dtype=np.float32)
  return plan, action


# --------------------------------------------------------------------------- flags
FLAG_COLUMNS = [
  "flag_no_sei", "flag_autopilot_engaged", "flag_fsd", "flag_autosteer", "flag_tacc",
  "flag_lane_change", "flag_blinker", "flag_turning", "flag_braking", "flag_low_speed",
  "flag_reverse_or_park", "flag_stopped", "flag_adjacent_left", "flag_adjacent_right",
  "usable_for_training",
]


def compute_flags(df: pd.DataFrame, pos: np.ndarray, yaw: np.ndarray, adjacent: pd.DataFrame | None,
                  min_speed: float = 1.0) -> pd.DataFrame:
  t = df["t_session"].to_numpy(float)
  n = len(df)
  v = df["speed_signed_mps"].to_numpy(float)
  ap = df["autopilot_state"].fillna(0).to_numpy(int)
  gear = df["gear_state"].fillna(1).to_numpy(int)
  bl = df["blinker_on_left"].fillna(False).to_numpy(bool)
  br = df["blinker_on_right"].fillna(False).to_numpy(bool)
  brake = df["brake_applied"].fillna(False).to_numpy(bool)
  yaw_u = np.unwrap(yaw)
  f = pd.DataFrame(index=df.index)
  f["flag_no_sei"] = ~df["sei_present"].to_numpy(bool)
  f["flag_fsd"] = ap == 1
  f["flag_autosteer"] = ap == 2
  f["flag_tacc"] = ap == 3
  f["flag_autopilot_engaged"] = np.isin(ap, [1, 2])
  lane = np.zeros(n, bool)
  turning = np.zeros(n, bool)
  for i in range(n):
    j = min(np.searchsorted(t, t[i] + 6.0), n - 1)
    dyaw = abs(yaw_u[j] - yaw_u[i])
    # lateral displacement in the ego frame at i over the next 6 s
    dx, dy = pos[j] - pos[i]
    lat = -np.sin(yaw_u[i]) * dx + np.cos(yaw_u[i]) * dy
    turning[i] = dyaw > np.radians(25)
    lane_geom = (2.0 < abs(lat) < 5.5) and dyaw < np.radians(12)
    lane[i] = lane_geom or ((bl[i] or br[i]) and dyaw < np.radians(12) and abs(lat) > 1.0)
  f["flag_lane_change"] = lane
  f["flag_blinker"] = bl | br
  f["flag_turning"] = turning
  f["flag_braking"] = brake
  f["flag_low_speed"] = np.abs(v) < 3.0
  f["flag_reverse_or_park"] = np.isin(gear, [0, 2])
  f["flag_stopped"] = np.abs(v) < min_speed
  for side in ("left", "right"):
    col = f"flag_adjacent_{side}"
    if adjacent is not None and col in adjacent.columns:
      f[col] = adjacent[col].to_numpy(bool)
    else:
      f[col] = False
  f["usable_for_training"] = ~(f["flag_no_sei"] | f["flag_reverse_or_park"]) & df["sei_present"].to_numpy(bool)
  return f


def desire_from_blinkers(df: pd.DataFrame, flags: pd.DataFrame) -> np.ndarray:
  d = np.zeros((len(df), DESIRE_LEN), dtype=np.float32)
  bl = df["blinker_on_left"].fillna(False).to_numpy(bool)
  br = df["blinker_on_right"].fillna(False).to_numpy(bool)
  lc = flags["flag_lane_change"].to_numpy(bool)
  d[:, 0] = 1.0
  left = bl & lc & ~br
  right = br & lc & ~bl
  d[left] = 0.0
  d[left, 3] = 1.0   # laneChangeLeft
  d[right] = 0.0
  d[right, 4] = 1.0  # laneChangeRight
  return d


# --------------------------------------------------------------------------- side cameras
class SideCameraIndex:
  """Lazily decodes one side camera and serves the 6-channel frame nearest a session time.

  Keeps only a small forward cache, so memory stays flat for long sessions.
  """

  def __init__(self, session: list[ClipGroup], camera: str, cache: int = 64):
    self.camera = camera
    self.cache_size = cache
    self.clips = []
    t0 = session[0].start_time
    for g in session:
      ci = g.clips.get(camera)
      if ci is None or not ci.ok:
        continue
      tr = extract_sei_track(ci.path)
      self.clips.append((ci, tr.frame_times + (g.start_time - t0).total_seconds()))
    self.times = np.concatenate([t for _, t in self.clips]) if self.clips else np.zeros(0)
    self._clip_i = 0
    self._gen = None
    self._next_k = 0
    self._cache: dict[int, np.ndarray] = {}
    self._offsets = np.cumsum([0] + [len(t) for _, t in self.clips])

  def _decode_until(self, gi: int) -> None:
    while gi not in self._cache:
      if self._gen is None:
        if self._clip_i >= len(self.clips):
          return
        ci, _ = self.clips[self._clip_i]
        self._gen = iter_decoded_frames(ci.path, ci.width, ci.height)
        self._next_k = 0
      fr = next(self._gen, None)
      ci, tt = self.clips[self._clip_i]
      if fr is None or self._next_k >= len(tt):
        self._gen = None
        self._clip_i += 1
        continue
      g = int(self._offsets[self._clip_i] + self._next_k)
      self._next_k += 1
      small = cv2.resize(fr, (MODEL_W, MODEL_H), interpolation=cv2.INTER_AREA)
      self._cache[g] = bgr_to_6ch(small)
      if len(self._cache) > self.cache_size:
        for key in sorted(self._cache)[:len(self._cache) - self.cache_size]:
          del self._cache[key]

  def at(self, t: float, tol: float = 0.1) -> np.ndarray:
    zero = np.zeros((6, 128, 256), np.uint8)
    if not len(self.times):
      return zero
    j = int(np.argmin(np.abs(self.times - t)))
    if abs(self.times[j] - t) > tol:
      return zero
    if j not in self._cache:
      if self._cache and j < min(self._cache):
        self._clip_i, self._gen, self._cache = 0, None, {}
      self._decode_until(j)
    return self._cache.get(j, zero)

# --------------------------------------------------------------------------- main builder
@dataclass
class BuildOptions:
  wheelbase: float = MODEL_Y_WHEELBASE_M
  steer_ratio: float = MODEL_Y_STEER_RATIO
  use_gps: str = "auto"            # auto | always | never
  front_hfov_deg: float = TESLA_FRONT_HFOV_DEG
  camera_model: CameraModel | None = None
  traffic_convention: tuple[float, float] = (1.0, 0.0)   # UAE: right-hand traffic
  action_t: tuple[float, float] = (0.2, 0.2)
  frame_stride: int = 1
  include_side_frames: bool = True
  adjacent_labels: str | None = None  # optional CSV: session_id,t_session,adjacent_left,adjacent_right
  extra: dict = field(default_factory=dict)


def _session_id(session: list[ClipGroup]) -> str:
  folder = session[0].folder.replace("/", "_") or "root"
  return f"{folder}_{session[0].timestamp}__{session[-1].timestamp}"


def build_session_samples(session: list[ClipGroup], out_dir: str | Path, opts: BuildOptions | None = None) -> dict:
  opts = opts or BuildOptions()
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  sid = _session_id(session)
  tel = session_telemetry(session, sid, "front")
  if tel.empty:
    return {"session_id": sid, "n_samples": 0, "reason": "no front camera telemetry"}
  tel_path = write_table(tel, out_dir / f"{sid}.telemetry.parquet")

  t = tel["t_session"].to_numpy(float)
  v = tel["speed_signed_mps"].fillna(0).to_numpy(float)
  steer = tel["steering_wheel_angle"].fillna(0).to_numpy(float)
  lat = tel["latitude_deg"].to_numpy(float)
  lon = tel["longitude_deg"].to_numpy(float)
  heading = tel["heading_deg"].to_numpy(float)
  gps_ok = np.isfinite(lat).mean() > 0.9
  left_pos, sign_src = detect_steer_sign_left_positive(steer, heading if gps_ok else None, t, v)

  pos_b, yaw_b = integrate_bicycle(t, v, steer, opts.wheelbase, opts.steer_ratio, left_pos)
  source = "bicycle"
  pos, yaw = pos_b, yaw_b
  if gps_ok and opts.use_gps != "never":
    en, hyaw = gps_to_local(pd.Series(lat).interpolate(limit_direction="both").to_numpy(),
                            pd.Series(lon).interpolate(limit_direction="both").to_numpy(),
                            pd.Series(heading).interpolate(limit_direction="both").to_numpy())
    if opts.use_gps == "always" or gps_trajectory_ego_consistent(en, t, np.abs(v)):
      # convert east/north to a trajectory; heading clockwise from north -> yaw in (east, north): pi/2 - h
      # world frame (north, east): heading h (clockwise from north) is exactly the right-positive
      # yaw of the bicycle convention, forward = (cos h, sin h), right = (-sin h, cos h).
      pos = en[:, ::-1]
      yaw = hyaw
      source = "gps"

  yaw = np.unwrap(yaw)  # GPS heading is wrapped to [0, 360); keep yaw continuous
  if source == "gps":
    lat0 = float(np.nanmedian(lat))
    lon0 = float(np.nanmedian(lon))
  else:
    # bicycle frame: x along the initial heading; anchor it at the first GPS fix if there is one
    fix = np.isfinite(lat) & np.isfinite(lon)
    lat0 = float(lat[fix][0]) if fix.any() else DEFAULT_ORIGIN[0]
    lon0 = float(lon[fix][0]) if fix.any() else DEFAULT_ORIGIN[1]

  adjacent = None
  if opts.adjacent_labels:
    lab = pd.read_csv(opts.adjacent_labels)
    if "session_id" in lab.columns:
      lab = lab[lab["session_id"] == sid]
    if len(lab):
      adjacent = pd.DataFrame({
        "flag_adjacent_left": np.interp(t, lab["t_session"], lab["adjacent_left"].astype(float)) > 0.5,
        "flag_adjacent_right": np.interp(t, lab["t_session"], lab["adjacent_right"].astype(float)) > 0.5,
      })
  flags = compute_flags(tel, pos, yaw, adjacent)
  desire = desire_from_blinkers(tel, flags)

  # decode front frames and warp (streaming: nothing full-resolution is kept)
  front_clips = [(g, g.clips["front"]) for g in session if "front" in g.clips and g.clips["front"].ok]
  cam_opt = opts.camera_model
  row_of = {(gid, int(fi)): r for r, (gid, fi) in enumerate(zip(tel["group_id"], tel["frame_idx"]))}
  side = {c: SideCameraIndex(session, c) for c in SIDE_CAMERAS} if opts.include_side_frames else {}

  rows, plans, actions, vs, desires, fidx, times = [], [], [], [], [], [], []
  # count samples up front (telemetry only) so image arrays can be written straight to disk
  stride = max(1, opts.frame_stride)
  expected = 0
  for g in session:
    ci = g.clips.get("front")
    if ci is None or not ci.ok:
      continue
    for k in range(ci.n_frames):
      r = row_of.get((g.group_id, k))
      if r is None or k % stride:
        continue
      if t[-1] - t[r] >= T_IDXS[-1] - 1e-6:
        expected += 1
  tmpdir = tempfile.TemporaryDirectory(dir=out_dir)
  td = Path(tmpdir.name)
  new_img = np.lib.format.open_memmap(td / "new_img.npy", mode="w+", dtype=np.uint8,
                                     shape=(expected, 2, 6, 128, 256))
  side_out: dict[str, np.ndarray] = {
    c: np.lib.format.open_memmap(td / f"side_{c}.npy", mode="w+", dtype=np.uint8, shape=(expected, 6, 128, 256))
    for c in side}
  for g, ci in front_clips:
    cam = cam_opt if (cam_opt is not None and cam_opt.width == ci.width) else \
      CameraModel.from_hfov(ci.width, ci.height, opts.front_hfov_deg)
    Hm = warp_matrix(cam, wide=False)
    Hw = warp_matrix(cam, wide=True)
    tr = extract_sei_track(ci.path)
    for k, fr in enumerate(iter_decoded_frames(ci.path, ci.width, ci.height)):
      if k >= len(tr.frame_times):
        break
      r = row_of.get((g.group_id, k))
      if r is None or (k % max(1, opts.frame_stride)):
        continue
      res = build_plan_targets(t, pos, yaw, v, r, opts.action_t)
      if res is None:
        continue
      plan, action = res
      m = cv2.warpPerspective(fr, Hm, (MODEL_W, MODEL_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
      w = cv2.warpPerspective(fr, Hw, (MODEL_W, MODEL_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
      if len(rows) >= expected:
        break
      new_img[len(rows)] = np.stack([bgr_to_6ch(m), bgr_to_6ch(w)])
      rows.append(r)
      plans.append(plan)
      actions.append(action)
      vs.append(v[r])
      desires.append(desire[r])
      fidx.append(k)
      times.append(t[r])
      for c, idx in side.items():
        side_out[c][len(rows) - 1] = idx.at(t[r])

  n = len(rows)

  def _stack(lst, shape, dtype):
    return np.stack(lst).astype(dtype) if lst else np.zeros((0, *shape), dtype)

  arrays = {
    "desire": _stack(desires, (DESIRE_LEN,), np.float32),
    "traffic_convention": np.tile(np.array(opts.traffic_convention, np.float32), (n, 1, 1)),
    "action_t": np.tile(np.array(opts.action_t, np.float32), (n, 1, 1)),
    "target_plan": _stack(plans, (IDX_N, PLAN_WIDTH), np.float32),
    "target_action": _stack(actions, (2,), np.float32),
    "v_ego": np.array(vs, np.float32),
    "frame_idx": np.array(fidx, np.int32),
    "t_session": np.array(times, np.float64),
  }
  fl = flags.iloc[rows].reset_index(drop=True) if n else flags.iloc[0:0].reset_index(drop=True)
  for c in FLAG_COLUMNS:
    arrays[c] = fl[c].to_numpy(bool) if n else np.zeros(0, bool)
  npz_path = out_dir / f"{sid}.npz"
  # Stream the big image arrays from disk-backed memmaps so peak RAM stays low on long sessions.
  new_img.flush()
  with zipfile.ZipFile(npz_path, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
    big = {"new_img": td / "new_img.npy"}
    big.update({f"side_{c}": td / f"side_{c}.npy" for c in side_out})
    for mm in side_out.values():
      mm.flush()
    for name, src in big.items():
      arr = np.load(src, mmap_mode="r")
      with zf.open(f"{name}.npy", "w", force_zip64=True) as fh:
        np.lib.format.write_array(fh, arr[:n])
      del arr
    for name, a in arrays.items():
      with zf.open(f"{name}.npy", "w", force_zip64=True) as fh:
        np.lib.format.write_array(fh, np.asanyarray(a))
  del new_img, side_out
  tmpdir.cleanup()

  # Full per-front-frame trajectory (not just kept samples) so exporters can write comma2k19 poses.
  traj_path = out_dir / f"{sid}.traj.npz"
  np.savez(traj_path, t_session=t, north=pos[:, 0], east=pos[:, 1], yaw=yaw, speed=v,
           group_id=tel["group_id"].astype(str).to_numpy(dtype=str), frame_idx=tel["frame_idx"].to_numpy(np.int32),
           origin=np.array([lat0, lon0], dtype=np.float64))

  index = tel.iloc[rows][["session_id", "group_id", "frame_idx", "t_session", "speed_signed_mps",
                          "steering_wheel_angle", "gear", "autopilot", "blinker_on_left", "blinker_on_right",
                          "brake_applied", "latitude_deg", "longitude_deg", "heading_deg"]].reset_index(drop=True) if n else pd.DataFrame()
  if n:
    index["sample_idx"] = np.arange(n)
    index = pd.concat([index, fl], axis=1)
  index.to_csv(out_dir / f"{sid}.index.csv", index=False)
  meta = {
    "session_id": sid, "n_samples": n, "n_front_frames": len(tel), "trajectory_source": source,
    "steer_sign": "left_positive" if left_pos else "right_positive", "steer_sign_source": sign_src,
    "gps_available": bool(gps_ok), "groups": [g.group_id for g in session],
    "telemetry": str(tel_path.name), "samples": npz_path.name, "trajectory": traj_path.name,
    "origin_lat_lon": [lat0, lon0],
    "flag_counts": {c: int(fl[c].sum()) for c in FLAG_COLUMNS} if n else {},
  }
  (out_dir / f"{sid}.meta.json").write_text(json.dumps(meta, indent=2))
  return meta
