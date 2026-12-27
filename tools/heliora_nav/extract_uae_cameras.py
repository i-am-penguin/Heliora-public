#!/usr/bin/env python3
"""Extract UAE highway=speed_camera nodes from a Geofabrik GCC OSM PBF.

Licence: © OpenStreetMap contributors, ODbL 1.0.
https://www.openstreetmap.org/copyright
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import osmium

UAE_BBOX = (22.60, 51.50, 26.20, 56.50)  # min_lat, min_lon, max_lat, max_lon


class CameraHandler(osmium.SimpleHandler):
  def __init__(self) -> None:
    super().__init__()
    self.cameras: list[dict] = []

  def node(self, n: osmium.osm.Node) -> None:
    tags = n.tags
    is_cam = tags.get("highway") == "speed_camera" or tags.get("enforcement") in ("maxspeed", "speed")
    if not is_cam:
      return
    if not n.location.valid():
      return
    lat, lon = float(n.location.lat), float(n.location.lon)
    min_lat, min_lon, max_lat, max_lon = UAE_BBOX
    if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
      return
    limit = 0.0
    raw = str(tags.get("maxspeed") or "").strip()
    try:
      limit = float(raw.split()[0]) if raw else 0.0
    except (TypeError, ValueError, IndexError):
      limit = 0.0
    self.cameras.append({
      "lat": round(lat, 6),
      "lon": round(lon, 6),
      "limit_kph": limit,
      "osm_id": int(n.id),
    })


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("pbf")
  ap.add_argument("-o", "--out", default="openpilot/selfdrive/heliora/data/uae_speed_cameras.json")
  args = ap.parse_args()
  h = CameraHandler()
  h.apply_file(args.pbf, locations=False)
  # Dedup near-identical nodes
  uniq: dict[tuple[float, float], dict] = {}
  for c in h.cameras:
    uniq[(c["lat"], c["lon"])] = c
  cameras = sorted(uniq.values(), key=lambda c: (c["lat"], c["lon"]))
  out = {
    "license": "ODbL 1.0, © OpenStreetMap contributors",
    "source": "Geofabrik gcc-states-latest.osm.pbf highway=speed_camera / enforcement=maxspeed",
    "count": len(cameras),
    "cameras": cameras,
  }
  path = Path(args.out)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
  print(f"wrote {len(cameras)} cameras to {path}")


if __name__ == "__main__":
  main()
