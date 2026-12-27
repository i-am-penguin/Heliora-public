"""Generate synthetic TeslaCam folders: tiny H.264 clips with injected Tesla-style SEI telemetry.

Used by the tests and for smoke-testing the pipeline without real footage:
  python -m training.teslacam.synthetic /tmp/TeslaCam --minutes 2
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from training.teslacam.ingest import CAMERAS
from training.teslacam.sei import build_sei_nal
from training.teslacam.samples import MODEL_Y_STEER_RATIO, MODEL_Y_WHEELBASE_M

SIZES = {"front": (160, 104)}
SIDE_SIZE = (96, 64)


@dataclass
class DriveProfile:
  fps: float = 30.0
  seconds: float = 60.0


_CACHE: dict = {}


def simulate_drive(t: np.ndarray, t_offset: float = 0.0, fps: float = 30.0) -> list[dict]:
  """A scripted drive: accelerate, cruise with Autosteer, lane change left with blinker, brake, turn right.

  Sampled at absolute times t + t_offset, continuous across consecutive clips.
  """
  tt = np.asarray(t, dtype=float) + t_offset
  cached = _CACHE.get(fps)
  if cached is None or cached[0] < tt[-1] - 1e-9:
    full_t = np.arange(int(round((tt[-1] + 1.0) * fps)) + 1) / fps
    cached = (full_t[-1], _simulate(full_t))
    _CACHE[fps] = cached
  base = cached[1]
  idx = np.clip(np.round(tt * fps).astype(int), 0, len(base) - 1)
  return [dict(base[i], frame_seq_no=int(round(x * fps)) + 5000) for i, x in zip(idx, tt)]

def _simulate(tt: np.ndarray) -> list[dict]:
  """A scripted drive: accelerate, cruise with Autosteer, lane change left with blinker, brake, turn right."""
  pass  # tt is absolute time
  out = []
  lat0, lon0 = 25.2048, 55.2708  # Dubai
  # integrate a simple trajectory for GPS
  x = y = h = 0.0
  prev = tt[0]
  for i, ti in enumerate(tt):
    # speed profile
    if ti < 10:
      v = 1.5 * ti
    elif ti < 40:
      v = 15.0
    elif ti < 50:
      v = 15.0 - 1.0 * (ti - 40)
    else:
      v = 5.0
    steer = 0.0
    blink_l = blink_r = False
    if 20 <= ti < 24:
      blink_l = True
      steer = 8.0 * np.sin(np.pi * (ti - 20) / 4)      # left nudge (positive = left)
    if ti >= 50:
      blink_r = True
      steer = -60.0                                     # right turn (negative)
    ap = 2 if 5 <= ti < 45 else 0
    brake = 40 <= ti < 45
    dt = ti - prev
    road = np.radians(steer / MODEL_Y_STEER_RATIO)
    yaw_rate_right = -(v * np.tan(road) / MODEL_Y_WHEELBASE_M)
    h_mid = h + 0.5 * yaw_rate_right * dt
    x += v * dt * np.cos(h_mid)
    y += v * dt * np.sin(h_mid)
    h += yaw_rate_right * dt
    prev = ti
    R = 6378137.0
    lat = lat0 + np.degrees(x / R)           # x north
    lon = lon0 + np.degrees(y / (R * np.cos(np.radians(lat0))))
    out.append({
      "version": 1, "gear_state": 1, "frame_seq_no": int(round(ti * 30)) + 5000,
      "vehicle_speed_mps": float(v), "accelerator_pedal_position": 0.0 if brake else 0.25,
      "steering_wheel_angle": float(steer), "blinker_on_left": bool(blink_l), "blinker_on_right": bool(blink_r),
      "brake_applied": bool(brake), "autopilot_state": int(ap),
      "latitude_deg": float(lat), "longitude_deg": float(lon), "heading_deg": float(np.degrees(h) % 360.0),
      "linear_acceleration_mps2_x": 1.5 if ti < 10 else (-1.0 if brake else 0.0),
      "linear_acceleration_mps2_y": 0.0, "linear_acceleration_mps2_z": 9.81,
    })
  return out


def _split_annexb(data: bytes) -> list[bytes]:
  starts = []
  i = 0
  while True:
    j = data.find(b"\x00\x00\x01", i)
    if j < 0:
      break
    starts.append(j + 3)
    i = j + 3
  nals = []
  for k, s in enumerate(starts):
    e = starts[k + 1] - 3 if k + 1 < len(starts) else len(data)
    nal = data[s:e]
    if k + 1 < len(starts):
      nal = nal.rstrip(b"\x00")
    nals.append(nal)
  return nals


def make_clip(path: Path, metas: list[dict], size: tuple[int, int], fps: float = 30.0, camera_tag: int = 0,
              drop_sei: set[int] | None = None) -> None:
  w, h = size
  n = len(metas)
  raw = subprocess.run([
    "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate={fps}",
    "-vf", f"hue=h={camera_tag * 50}", "-frames:v", str(n), "-c:v", "libx264", "-preset", "ultrafast",
    "-bf", "0", "-pix_fmt", "yuv420p", "-f", "h264", "-"], stdout=subprocess.PIPE, check=True).stdout
  out = bytearray()
  fi = 0
  for nal in _split_annexb(raw):
    t = nal[0] & 0x1F
    if t in (1, 5) and (nal[1] & 0x80):
      if fi < n and not (drop_sei and fi in drop_sei):
        out += b"\x00\x00\x00\x01" + build_sei_nal(metas[fi])
      fi += 1
    out += b"\x00\x00\x00\x01" + nal
  tmp = path.with_suffix(".h264")
  tmp.write_bytes(bytes(out))
  subprocess.run(["ffmpeg", "-v", "error", "-y", "-r", str(fps), "-f", "h264", "-i", str(tmp), "-c", "copy", str(path)],
                 check=True)
  tmp.unlink()


def make_teslacam_folder(root: Path, minutes: int = 2, seconds_per_clip: float = 60.0, fps: float = 30.0,
                         start: str = "2026-12-27_16-30-00", folder: str = "RecentClips",
                         missing: dict[int, list[str]] | None = None) -> Path:
  from datetime import datetime, timedelta
  root = Path(root)
  d = root / "TeslaCam" / folder
  d.mkdir(parents=True, exist_ok=True)
  t_start = datetime.strptime(start, "%Y-%m-%d_%H-%M-%S")
  n = int(round(seconds_per_clip * fps))
  for m in range(minutes):
    ts = (t_start + timedelta(minutes=m)).strftime("%Y-%m-%d_%H-%M-%S")
    t = np.arange(n) / fps
    metas = simulate_drive(t, t_offset=m * seconds_per_clip, fps=fps)
    for ci, cam in enumerate(CAMERAS):
      if missing and cam in missing.get(m, []):
        continue
      size = SIZES.get(cam, SIDE_SIZE)
      make_clip(d / f"{ts}-{cam}.mp4", metas, size, fps, camera_tag=ci)
  return root / "TeslaCam"


if __name__ == "__main__":
  import argparse
  ap = argparse.ArgumentParser(description="Generate a synthetic TeslaCam folder with injected SEI telemetry.")
  ap.add_argument("root", help="output folder (a TeslaCam/ subfolder is created)")
  ap.add_argument("--minutes", type=int, default=2)
  ap.add_argument("--seconds", type=float, default=60.0)
  ap.add_argument("--fps", type=float, default=30.0)
  a = ap.parse_args()
  print(make_teslacam_folder(Path(a.root), minutes=a.minutes, seconds_per_clip=a.seconds, fps=a.fps))
