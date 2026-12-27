"""CPU novel-view approximation: ground-plane perspective warp of real camera frames."""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np

# comma / Tesla-ish pinhole at 640x480 decode size
CAM_W = 640
CAM_H = 480
FX = 910.0 * (CAM_W / 1164.0)
FY = 910.0 * (CAM_H / 874.0)
CX = CAM_W * 0.5
CY = CAM_H * 0.52
CAM_HEIGHT_M = 1.22


def decode_video_bgr(path: Path, max_frames: int = 80, width: int = CAM_W, height: int = CAM_H) -> np.ndarray | None:
  if path is None or not Path(path).exists():
    return None
  cmd = [
    "ffmpeg", "-v", "error", "-i", str(path),
    "-vf", f"scale={width}:{height}",
    "-frames:v", str(max_frames),
    "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
  ]
  try:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
  except Exception:
    return None
  raw = proc.stdout
  frame_bytes = width * height * 3
  n = len(raw) // frame_bytes
  if n <= 0:
    return None
  return np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, height, width, 3).copy()


def _ground_homography(lat_m: float, yaw_rad: float, pitch_rad: float = 0.0) -> np.ndarray:
  """Approximate image warp when the ego camera translates laterally and yaws."""
  # Pixel -> camera ray, intersect z = -h, apply inverse ego motion, reproject.
  # Use a 3x3 homography fitted from four ground points.
  src = np.array([
    [CX - 80, CY + 90],
    [CX + 80, CY + 90],
    [CX - 140, CAM_H - 8],
    [CX + 140, CAM_H - 8],
  ], dtype=np.float64)
  dst = []
  cyaw, syaw = math.cos(-yaw_rad), math.sin(-yaw_rad)
  for u, v in src:
    x = (u - CX) / FX
    y = (v - CY) / FY
    # camera: x right, y down, z forward. Ground plane at y_cam = CAM_HEIGHT.
    denom = y + 1e-3
    z = CAM_HEIGHT_M / denom
    X = x * z
    Y = z
    # inverse of ego lateral (+left) and yaw
    X2 = cyaw * (X + lat_m) + syaw * Y
    Y2 = -syaw * (X + lat_m) + cyaw * Y
    Y2 = max(Y2, 1.0)
    u2 = FX * (X2 / Y2) + CX
    v2 = FY * ((CAM_HEIGHT_M / Y2) + pitch_rad) + CY
    dst.append([u2, v2])
  dst = np.array(dst, dtype=np.float64)
  return _fit_homography(src, dst)


def _fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
  A = []
  for (x, y), (u, v) in zip(src, dst):
    A.append([-x, -y, -1, 0, 0, 0, x * u, y * u, u])
    A.append([0, 0, 0, -x, -y, -1, x * v, y * v, v])
  A = np.asarray(A, dtype=np.float64)
  _, _, vt = np.linalg.svd(A)
  H = vt[-1].reshape(3, 3)
  if abs(H[2, 2]) > 1e-12:
    H = H / H[2, 2]
  return H


def warp_bgr(img: np.ndarray, lat_m: float, yaw_rad: float, pitch_rad: float = 0.0) -> np.ndarray:
  H = _ground_homography(lat_m, yaw_rad, pitch_rad)
  h, w = img.shape[:2]
  ys, xs = np.indices((h, w), dtype=np.float64)
  ones = np.ones_like(xs)
  pix = np.stack([xs, ys, ones], axis=-1).reshape(-1, 3).T
  try:
    Hinv = np.linalg.inv(H)
  except np.linalg.LinAlgError:
    return img
  src = Hinv @ pix
  src /= np.clip(src[2], 1e-6, None)
  map_x = src[0].reshape(h, w)
  map_y = src[1].reshape(h, w)
  x0 = np.clip(np.floor(map_x).astype(np.int32), 0, w - 1)
  y0 = np.clip(np.floor(map_y).astype(np.int32), 0, h - 1)
  out = img[y0, x0]
  oob = (map_x < 0) | (map_x >= w - 1) | (map_y < 0) | (map_y >= h - 1)
  out = out.copy()
  out[oob] = 0
  return out


def apply_uae_photometry(img: np.ndarray, weather: str) -> np.ndarray:
  x = img.astype(np.float32)
  w = (weather or "clear").lower()
  if w == "night":
    x = 18.0 + 0.28 * x
    x[..., 0] *= 1.05  # slight blue
  elif w in ("sand_haze", "sandstorm"):
    haze = np.array([150.0, 175.0, 196.0], dtype=np.float32)  # BGR sand
    alpha = 0.45 if w == "sand_haze" else 0.68
    x = (1.0 - alpha) * x + alpha * haze
    x = 0.85 * x + 18.0
  elif w == "faded_lines":
    x = 0.92 * x + 10.0
  return np.clip(x, 0, 255).astype(np.uint8)


def estimate_lane_center_bias_m(img: np.ndarray) -> float:
  """Cheap CPU lane-centre proxy from the lower third of a road frame."""
  h, w = img.shape[:2]
  roi = img[int(h * 0.62):, :, :]
  gray = roi.mean(axis=2)
  # painted lines are brighter than asphalt
  col = gray.mean(axis=0)
  col = col - col.mean()
  left = col[: w // 2]
  right = col[w // 2:]
  li = int(np.argmax(left))
  ri = int(np.argmax(right)) + w // 2
  if col[li] < 4.0 or col[ri] < 4.0:
    return 0.0
  mid = 0.5 * (li + ri)
  # ~3.65 m lane across ~0.55 of image width at the bumper
  px_per_m = (0.55 * w) / 3.65
  return float((mid - w * 0.5) / max(px_per_m, 1.0))
