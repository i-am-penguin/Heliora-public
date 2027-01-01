"""PandaSet front camera (CC BY 4.0): pictures with measured positions of the road users in them."""
from __future__ import annotations

import gzip
import json
import pickle
from pathlib import Path

import cv2
import numpy as np

CLASSES = {
  "Pedestrian": "pedestrian", "Pedestrian with Object": "pedestrian",
  "Bicycle": "cyclist", "Motorcycle": "cyclist", "Motorized Scooter": "cyclist", "Personal Mobility Device": "cyclist",
  "Car": "vehicle", "Pickup Truck": "vehicle", "Medium-sized Truck": "vehicle", "Semi-truck": "vehicle", "Bus": "vehicle",
  "Other Vehicle - Construction Vehicle": "vehicle", "Other Vehicle - Uncommon": "vehicle", "Emergency Vehicle": "vehicle",
  "Tram / Subway": "vehicle", "Towed Object": "vehicle",
  "Animals - Other": "animal",
}
WIDTH, HEIGHT = 1920, 1080
CAMERA_HEIGHT_M = 2.18  # median height above the wheels of cars and the feet of people nearby
# Direction of travel in the camera's frame (right, down): the median over all scenes in which the car moves. This is what
# openpilot's calibration would settle on. Hills and the car's nodding are left in, because the comma has them too.
MOUNTING = (0.0027, -0.0013)


class _TablesOnly(pickle.Unpickler):
  """The annotations are pickles from the internet, so allow nothing but what a pandas table is made of."""
  NAMES = {"DataFrame", "BlockManager", "Index", "RangeIndex", "Int64Index", "new_block", "_unpickle_block", "_new_Index",
           "ndarray", "dtype", "_reconstruct", "scalar", "_frombuffer"}

  def find_class(self, module: str, name: str):
    if (module.split(".", maxsplit=1)[0] in ("pandas", "numpy") and name in self.NAMES) or (module, name) == ("builtins", "slice"):
      return super().find_class(module, name)
    raise pickle.UnpicklingError(f"not allowed: {module}.{name}")


def _rotation(q: dict[str, float]) -> np.ndarray:
  w, x, y, z = q["w"], q["x"], q["y"], q["z"]
  return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Scene:
  """8 seconds at 10 Hz. Camera frame: x right, y down, z ahead."""

  def __init__(self, folder: Path) -> None:
    self.folder, self.name = folder, folder.name
    camera = folder / "camera" / "front_camera"
    k = json.loads((camera / "intrinsics.json").read_text())
    self.focal, self.cx, self.cy = k["fx"], k["cx"], k["cy"]
    poses = json.loads((camera / "poses.json").read_text())
    self.rotation = np.array([_rotation(p["heading"]) for p in poses])
    self.position = np.array([[p["position"][a] for a in "xyz"] for p in poses])

  def __len__(self) -> int:
    return len(self.position)

  @property
  def horizon(self) -> tuple[float, float]:
    return self.cx + self.focal * MOUNTING[0], self.cy + self.focal * MOUNTING[1]

  def image_path(self, i: int) -> Path:
    return self.folder / "camera" / "front_camera" / f"{i:02d}.jpg"

  def image(self, i: int) -> np.ndarray:
    return cv2.imread(str(self.image_path(i)))

  def objects(self, i: int, labels: tuple[str, ...] = ()) -> list[dict]:
    """Road users in the picture, and what has one of the other ``labels``, nearest first: class,
    box, meters ahead and to the right, share hidden by nearer ones."""
    with gzip.open(self.folder / "annotations" / "cuboids" / f"{i:02d}.pkl.gz") as f:
      table = _TablesOnly(f).load()
    # Where the two lidars overlap, each road user is in the table twice.
    table = table[table["label"].isin([*CLASSES, *labels]) & (table["cuboids.sensor_id"] != 1)]
    out = []
    size = table[["dimensions.x", "dimensions.y", "dimensions.z"]].to_numpy(float)
    center = table[["position.x", "position.y", "position.z"]].to_numpy(float)
    unit = np.array([[a, b, c] for a in (-0.5, 0.5) for b in (-0.5, 0.5) for c in (-0.5, 0.5)])
    for label, uuid, yaw, s, c in zip(table["label"], table["uuid"], table["yaw"], size, center, strict=True):
      cos, sin = np.cos(yaw), np.sin(yaw)
      corners = (unit * s) @ np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]]) + c
      p = (corners - self.position[i]) @ self.rotation[i]
      if p[:, 2].min() < 1.0:
        continue
      u, v = p[:, 0] / p[:, 2] * self.focal + self.cx, p[:, 1] / p[:, 2] * self.focal + self.cy
      box = (float(u.min()), float(v.min()), float(u.max()), float(v.max()))
      if box[2] < 0 or box[0] > WIDTH or box[3] < 0 or box[1] > HEIGHT:
        continue
      out.append({"cls": CLASSES.get(label, ""), "label": label, "id": uuid, "box": box, "ahead": float(p[:, 2].mean()), "near": float(p[:, 2].min()),
                  "right": float(p[:, 0].mean()), "height": float(s[2]), "cut": box[0] < 0 or box[2] > WIDTH or box[3] > HEIGHT})
    out.sort(key=lambda o: o["ahead"])
    for k, o in enumerate(out):
      x = np.linspace(o["box"][0], o["box"][2], 12)[None]
      y = np.linspace(o["box"][1], o["box"][3], 24)[:, None]
      hidden = np.zeros((24, 12), bool)
      for other in out[:k]:
        b = other["box"]
        if other["ahead"] < o["ahead"] - 1.0:
          hidden |= (x > b[0]) & (x < b[2]) & (y > b[1]) & (y < b[3])
      o["hidden"] = float(hidden.mean())
    return out


def scenes(root: Path) -> list[Scene]:
  return [Scene(p) for p in sorted(root.iterdir()) if (p / "camera").is_dir()]
