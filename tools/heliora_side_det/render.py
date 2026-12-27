"""
CPU Tesla HW4 5-camera renderer.

Uses the production tap-box calibration (ISO 8855) so detector labels and 3D
unprojection share one geometry. Draws a road plane, lane markings, and
simple 3D actors (vehicle / motorcycle / pedestrian) with domain randomisation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from openpilot.system.heliora_multicam.calibration import MultiCamCalibrationBank
from tools.heliora_tapbox.cameras import MODEL_Y_JUNIPER_HW4_CAMERAS, TeslaCameraId

SIDE_CAMERAS: tuple[TeslaCameraId, ...] = (
  TeslaCameraId.REPEATER_LEFT,
  TeslaCameraId.REPEATER_RIGHT,
  TeslaCameraId.PILLAR_LEFT,
  TeslaCameraId.PILLAR_RIGHT,
  TeslaCameraId.REAR,
  TeslaCameraId.FRONT_WIDE,
)

CLASS_SIZE = {
  "vehicle": (4.6, 1.85, 1.50),
  "motorcycle": (2.1, 0.75, 1.35),
  "pedestrian": (0.55, 0.55, 1.70),
}

SIM_TO_TAPBOX = {
  "tesla_left_repeater": TeslaCameraId.REPEATER_LEFT,
  "tesla_right_repeater": TeslaCameraId.REPEATER_RIGHT,
  "tesla_left_pillar": TeslaCameraId.PILLAR_LEFT,
  "tesla_right_pillar": TeslaCameraId.PILLAR_RIGHT,
  "tesla_rear": TeslaCameraId.REAR,
}


@dataclass
class Actor3D:
  cls_name: str
  x_m: float          # ISO +forward
  y_m: float          # ISO +left
  yaw_rad: float = 0.0
  vx_mps: float = 0.0
  vy_mps: float = 0.0
  color: tuple[int, int, int] = (40, 40, 180)


@dataclass
class RenderedView:
  cam_id: TeslaCameraId
  image: np.ndarray          # HxWx3 BGR
  boxes: list[tuple[float, float, float, float, str]]  # x1,y1,x2,y2,cls


def _fill_poly(img: np.ndarray, pts: list[tuple[int, int]], color: tuple[int, int, int]) -> None:
  if len(pts) < 3:
    return
  h, w = img.shape[:2]
  xs = [p[0] for p in pts]
  ys = [p[1] for p in pts]
  minx, maxx = max(0, min(xs)), min(w - 1, max(xs))
  miny, maxy = max(0, min(ys)), min(h - 1, max(ys))
  if minx > maxx or miny > maxy:
    return
  # Scanline fill
  for y in range(miny, maxy + 1):
    nodes: list[int] = []
    j = len(pts) - 1
    for i, (xi, yi) in enumerate(pts):
      xj, yj = pts[j]
      if (yi < y and yj >= y) or (yj < y and yi >= y):
        xint = int(xi + (y - yi) / (yj - yi + 1e-9) * (xj - xi))
        nodes.append(xint)
      j = i
    nodes.sort()
    for a, b in zip(nodes[0::2], nodes[1::2], strict=False):
      xa, xb = max(minx, a), min(maxx, b)
      if xa <= xb:
        img[y, xa:xb + 1] = color


def _project_box(cal, actor: Actor3D) -> list[tuple[float, float]] | None:
  length, width, height = CLASS_SIZE[actor.cls_name]
  c, s = math.cos(actor.yaw_rad), math.sin(actor.yaw_rad)
  corners_local = [
    ( length / 2,  width / 2, 0.0),
    ( length / 2, -width / 2, 0.0),
    (-length / 2, -width / 2, 0.0),
    (-length / 2,  width / 2, 0.0),
    ( length / 2,  width / 2, height),
    ( length / 2, -width / 2, height),
    (-length / 2, -width / 2, height),
    (-length / 2,  width / 2, height),
  ]
  uvs: list[tuple[float, float]] = []
  for lx, ly, lz in corners_local:
    x = actor.x_m + c * lx - s * ly
    y = actor.y_m + s * lx + c * ly
    uv = cal.ground_to_pixel(x, y, lz)
    if uv is None:
      return None
    uvs.append(uv)
  return uvs


def render_camera(
  cam_id: TeslaCameraId,
  actors: list[Actor3D],
  bank: MultiCamCalibrationBank | None = None,
  rng: np.random.Generator | None = None,
  weather: str = "clear",
) -> RenderedView:
  bank = bank or MultiCamCalibrationBank()
  rng = rng or np.random.default_rng(0)
  cfg = MODEL_Y_JUNIPER_HW4_CAMERAS[cam_id]
  cal = bank.get(cam_id)
  h, w = cfg.stream_height, cfg.stream_width
  img = np.zeros((h, w, 3), dtype=np.uint8)

  sky = np.array([210, 190, 150] if weather != "night" else [28, 24, 22], dtype=np.uint8)
  road = np.array([78, 78, 82] if weather != "night" else [22, 22, 24], dtype=np.uint8)
  img[:] = sky
  horizon = int(h * (0.42 + 0.04 * rng.normal()))
  horizon = int(np.clip(horizon, int(h * 0.28), int(h * 0.58)))
  img[horizon:] = road
  # Procedural asphalt / sky texture so renders are less flat than solid fills
  sky_grad = np.linspace(1.08, 0.88, horizon, dtype=np.float32)[:, None, None]
  img[:horizon] = np.clip(img[:horizon].astype(np.float32) * sky_grad, 0, 255).astype(np.uint8)
  asphalt = rng.integers(-10, 11, size=(h - horizon, w, 1), dtype=np.int16)
  img[horizon:] = np.clip(img[horizon:].astype(np.int16) + asphalt, 0, 255).astype(np.uint8)

  # Lane markings via ground projection of ISO lane lines at y = ±1.825, ±5.475
  mark = (230, 230, 230) if weather != "night" else (140, 140, 140)
  for y_lane in (-5.475, -1.825, 1.825, 5.475):
    prev = None
    for x in np.linspace(-40.0, 40.0, 80):
      uv = cal.ground_to_pixel(float(x), float(y_lane), 0.0)
      if uv is None:
        prev = None
        continue
      u, v = int(round(uv[0])), int(round(uv[1]))
      if prev is not None and 0 <= u < w and 0 <= v < h:
        u0, v0 = prev
        steps = max(abs(u - u0), abs(v - v0), 1)
        for t in range(steps + 1):
          uu = int(u0 + (u - u0) * t / steps)
          vv = int(v0 + (v - v0) * t / steps)
          if 0 <= uu < w and 0 <= vv < h:
            img[max(0, vv - 1):min(h, vv + 2), max(0, uu - 1):min(w, uu + 2)] = mark
      prev = (u, v) if (0 <= u < w and 0 <= v < h) else None

  boxes: list[tuple[float, float, float, float, str]] = []
  # Draw far actors first
  ordered = sorted(actors, key=lambda a: -(a.x_m ** 2 + a.y_m ** 2))
  for actor in ordered:
    uvs = _project_box(cal, actor)
    if uvs is None:
      continue
    us = [p[0] for p in uvs]
    vs = [p[1] for p in uvs]
    x1, x2 = min(us), max(us)
    y1, y2 = min(vs), max(vs)
    if x2 < 0 or y2 < 0 or x1 >= w or y1 >= h:
      continue
    if (x2 - x1) < 4 or (y2 - y1) < 4:
      continue
    body = tuple(int(c) for c in actor.color)
    # 3D faces: bottom 0-3, top 4-7
    faces = [
      [0, 1, 5, 4],
      [1, 2, 6, 5],
      [2, 3, 7, 6],
      [3, 0, 4, 7],
      [4, 5, 6, 7],
    ]
    shade = [0.75, 0.90, 0.65, 0.85, 1.05]
    for face, sh in zip(faces, shade, strict=True):
      pts = [(int(round(uvs[i][0])), int(round(uvs[i][1]))) for i in face]
      col = tuple(int(np.clip(ch * sh, 0, 255)) for ch in body)
      _fill_poly(img, pts, col)
    # Windows / lights to look less like a flat blob
    if actor.cls_name == "vehicle":
      wx1, wy1 = int(np.clip(x1 + 0.25 * (x2 - x1), 0, w - 1)), int(np.clip(y1 + 0.12 * (y2 - y1), 0, h - 1))
      wx2, wy2 = int(np.clip(x1 + 0.75 * (x2 - x1), 0, w - 1)), int(np.clip(y1 + 0.42 * (y2 - y1), 0, h - 1))
      if wx2 > wx1 and wy2 > wy1:
        img[wy1:wy2, wx1:wx2] = (30, 30, 40)
    boxes.append((
      float(np.clip(x1, 0, w - 1)),
      float(np.clip(y1, 0, h - 1)),
      float(np.clip(x2, 0, w - 1)),
      float(np.clip(y2, 0, h - 1)),
      actor.cls_name,
    ))

  img, boxes = apply_domain_randomisation(img, boxes, cfg.hfov_deg, rng, weather)
  return RenderedView(cam_id=cam_id, image=img, boxes=boxes)


def _radial_distort(img: np.ndarray, boxes: list, k1: float) -> tuple[np.ndarray, list]:
  """Apply barrel distortion approximating Tesla wide/fisheye FOVs and warp box corners."""
  h, w = img.shape[:2]
  if abs(k1) < 1e-4:
    return img, boxes
  ys, xs = np.indices((h, w), dtype=np.float32)
  cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
  nx = (xs - cx) / max(cx, 1.0)
  ny = (ys - cy) / max(cy, 1.0)
  r2 = nx * nx + ny * ny
  factor = 1.0 + k1 * r2
  map_x = (nx * factor) * cx + cx
  map_y = (ny * factor) * cy + cy
  try:
    import cv2
    warped = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
  except Exception:
    warped = img
  new_boxes = []
  for x1, y1, x2, y2, cls in boxes:
    corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    mapped = []
    for u, v in corners:
      nx_ = (u - cx) / max(cx, 1.0)
      ny_ = (v - cy) / max(cy, 1.0)
      # inverse-ish: undistort sample so label follows the warped pixels
      r2_ = nx_ * nx_ + ny_ * ny_
      f = 1.0 / max(1.0 + k1 * r2_, 1e-3)
      mapped.append((nx_ * f * cx + cx, ny_ * f * cy + cy))
    us = [p[0] for p in mapped]
    vs = [p[1] for p in mapped]
    new_boxes.append((
      float(np.clip(min(us), 0, w - 1)),
      float(np.clip(min(vs), 0, h - 1)),
      float(np.clip(max(us), 0, w - 1)),
      float(np.clip(max(vs), 0, h - 1)),
      cls,
    ))
  return warped, new_boxes


def apply_domain_randomisation(
  img: np.ndarray,
  boxes: list,
  hfov_deg: float,
  rng: np.random.Generator,
  weather: str,
) -> tuple[np.ndarray, list]:
  out = img.astype(np.float32)
  h, w = img.shape[:2]

  # Lighting / exposure
  gain = float(rng.uniform(0.72, 1.28))
  out *= gain

  if weather == "sand_haze":
    veil = np.array([138, 185, 218], dtype=np.float32)
    yy = np.linspace(0.85, 0.30, h, dtype=np.float32)[:, None, None]
    alpha = float(rng.uniform(0.22, 0.48))
    out = out * (1.0 - alpha * yy) + veil * (alpha * yy)
  elif weather == "night":
    out *= float(rng.uniform(0.28, 0.55))
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    cone = np.clip((yy - 0.45) * 2.0, 0.0, 1.0) * np.exp(-2.2 * xx ** 2)
    out += cone[:, :, None] * float(rng.uniform(25.0, 55.0))
  elif weather == "sun_glare":
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    cx = float(rng.uniform(-0.45, 0.45))
    bloom = np.exp(-((xx - cx) ** 2 / 0.16 + (yy - 0.28) ** 2 / 0.05))
    glare = np.array([185.0, 235.0, 255.0], dtype=np.float32)
    out += bloom[:, :, None] * float(rng.uniform(50.0, 120.0)) * (glare / 255.0)

  # Real-photo-like texture: asphalt grain + sky gradient already present; add chroma noise
  grain = rng.normal(0.0, float(rng.uniform(2.0, 6.5)), size=out.shape)
  out += grain
  img_u8 = np.clip(out, 0, 255).astype(np.uint8)

  # Motion blur on a subset of frames
  if rng.random() < 0.35:
    k = int(rng.choice([3, 5, 7]))
    kernel = np.zeros((k, k), dtype=np.float32)
    if rng.random() < 0.5:
      kernel[k // 2, :] = 1.0 / k
    else:
      kernel[:, k // 2] = 1.0 / k
    try:
      import cv2
      img_u8 = cv2.filter2D(img_u8, -1, kernel)
    except Exception:
      pass

  # Lens distortion scaled by the real Tesla HFOV
  k1 = 0.04 + 0.0035 * max(0.0, float(hfov_deg) - 60.0)
  k1 *= float(rng.uniform(0.75, 1.25))
  img_u8, boxes = _radial_distort(img_u8, boxes, k1)
  return img_u8, boxes


def render_rig(actors: list[Actor3D], rng: np.random.Generator | None = None, weather: str = "clear") -> dict[TeslaCameraId, RenderedView]:
  bank = MultiCamCalibrationBank()
  rng = rng or np.random.default_rng(0)
  return {cid: render_camera(cid, actors, bank, rng, weather) for cid in SIDE_CAMERAS}


def random_scene(rng: np.random.Generator) -> tuple[list[Actor3D], str]:
  weather = str(rng.choice(["clear", "clear", "sand_haze", "night", "sun_glare"]))
  actors: list[Actor3D] = []
  n = int(rng.integers(1, 6))
  palette = {
    "vehicle": [(40, 40, 190), (30, 30, 30), (200, 200, 200), (20, 90, 180), (40, 140, 40)],
    "motorcycle": [(20, 20, 20), (40, 40, 160), (180, 80, 20)],
    "pedestrian": [(40, 70, 160), (30, 30, 30), (180, 160, 80)],
  }
  for _ in range(n):
    cls = str(rng.choice(["vehicle", "vehicle", "vehicle", "motorcycle", "pedestrian"]))
    # Mix adjacent, rear, and cut-in geometries
    mode = str(rng.choice(["left", "right", "rear", "ahead_side"]))
    if mode == "left":
      x, y = float(rng.uniform(-18, 10)), float(rng.uniform(2.4, 5.2))
    elif mode == "right":
      x, y = float(rng.uniform(-18, 10)), float(rng.uniform(-5.2, -2.4))
    elif mode == "rear":
      x, y = float(rng.uniform(-40, -6)), float(rng.uniform(-4.0, 4.0))
    else:
      x, y = float(rng.uniform(4, 22)), float(rng.uniform(-5.0, 5.0))
    color = palette[cls][int(rng.integers(0, len(palette[cls])))]
    actors.append(Actor3D(cls_name=cls, x_m=x, y_m=y, yaw_rad=float(rng.normal(0, 0.05)), color=color))
  return actors, weather
