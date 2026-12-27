#!/usr/bin/env python3
"""
Build an offline UAE spatial feature index (uae_map_features.json) from OpenStreetMap data.

Licence notice (ODbL 1.0):
  OpenStreetMap data is © OpenStreetMap contributors and licensed under the Open Database License
  (ODbL 1.0): https://www.openstreetmap.org/copyright
  Any redistributed extract built by this script MUST preserve the ODbL attribution metadata block.

Supported inputs:
  * Overpass API JSON export (--overpass-json) covering UAE (ISO3166-1=AE) for:
      - highway=* with maxspeed=*
      - junction=roundabout
      - tunnel=yes
      - barrier=toll_booth (Salik / Darb)
      - amenity=school / zone:traffic=AE:school
  * Merges with Heliora's verified statutory overrides (e.g., Abu Dhabi E311 100 km/h from 14 Sep 2026).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

from openpilot.selfdrive.heliora.uae_osm import DEFAULT_SEED_PATH
from openpilot.selfdrive.heliora.uae_rules import resolve_emirate


def _parse_maxspeed_kph(raw: Any) -> float:
  if raw is None:
    return 0.0
  m = re.search(r"(\d{2,3})", str(raw))
  if not m:
    return 0.0
  val = float(m.group(1))
  return val if 20.0 <= val <= 160.0 else 0.0


def parse_overpass_elements(elements: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
  """Convert Overpass API JSON elements into Heliora UAEMapIndex buckets."""
  roundabouts: list[dict[str, Any]] = []
  tunnels: list[dict[str, Any]] = []
  toll_gates: list[dict[str, Any]] = []
  school_zones: list[dict[str, Any]] = []

  for el in elements:
    tags = el.get("tags") or {}
    lat = el.get("lat") or (el.get("center") or {}).get("lat")
    lon = el.get("lon") or (el.get("center") or {}).get("lon")
    if lat is None or lon is None:
      continue
    lat_f, lon_f = float(lat), float(lon)
    emirate = resolve_emirate(lat_f, lon_f).value
    eid = f"osm_{el.get('type', 'n')}_{el.get('id', 0)}"
    name = str(tags.get("name:en") or tags.get("name") or eid)

    if tags.get("junction") == "roundabout":
      roundabouts.append({
        "id": eid, "name": name, "emirate": emirate,
        "lat": lat_f, "lon": lon_f, "radius_m": 60,
        "lanes": int(tags.get("lanes", 2)) if str(tags.get("lanes", "")).isdigit() else 2,
      })
    if tags.get("tunnel") in ("yes", "building_passage"):
      tunnels.append({
        "id": eid, "name": name, "emirate": emirate,
        "lat": lat_f, "lon": lon_f, "radius_m": 250,
        "maxspeed_kph": _parse_maxspeed_kph(tags.get("maxspeed")) or 80.0,
      })
    if tags.get("barrier") == "toll_booth" or "salik" in name.lower() or "darb" in name.lower():
      op = "Salik" if emirate == "DUBAI" else ("Darb" if emirate == "ABU_DHABI" else "Toll")
      toll_gates.append({
        "id": eid, "name": name, "operator": op, "emirate": emirate,
        "lat": lat_f, "lon": lon_f, "radius_m": 120,
      })
    if tags.get("amenity") == "school" or tags.get("zone:traffic") == "AE:school":
      school_zones.append({
        "id": eid, "name": name, "emirate": emirate,
        "lat": lat_f, "lon": lon_f, "radius_m": 250,
        "limit_kph": 30.0 if emirate == "DUBAI" else 40.0,
      })

  return {
    "roundabouts": roundabouts,
    "tunnels": tunnels,
    "toll_gates": toll_gates,
    "school_zones": school_zones,
  }


def build_extract(overpass_json: Path | None, out_path: Path, merge_seed: bool = True) -> dict[str, Any]:
  base = json.loads(DEFAULT_SEED_PATH.read_text(encoding="utf-8")) if (merge_seed and DEFAULT_SEED_PATH.exists()) else {
    "speed_corridors": [], "toll_gates": [], "tunnels": [],
    "roundabouts": [], "school_zones": [], "no_lane_change_zones": [],
  }
  if overpass_json is not None and overpass_json.exists():
    raw = json.loads(overpass_json.read_text(encoding="utf-8"))
    parsed = parse_overpass_elements(raw.get("elements", []))
    for key, items in parsed.items():
      existing_ids = {x["id"] for x in base.get(key, [])}
      base.setdefault(key, []).extend([x for x in items if x["id"] not in existing_ids])

  base["metadata"] = {
    "licence": "ODbL-1.0",
    "attribution": "© OpenStreetMap contributors (https://www.openstreetmap.org/copyright)",
    "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    "source": str(overpass_json) if overpass_json else "heliora_seed_only",
  }
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_text(json.dumps(base, indent=2), encoding="utf-8")
  return base


def main() -> None:
  ap = argparse.ArgumentParser(description="Build ODbL-attributed UAE OSM feature index for Heliora")
  ap.add_argument("--overpass-json", type=Path, default=None, help="Optional Overpass API JSON export for UAE")
  ap.add_argument("--out", type=Path, default=Path("data/uae_map_features.json"))
  ap.add_argument("--no-merge-seed", action="store_true")
  args = ap.parse_args()
  res = build_extract(args.overpass_json, args.out, merge_seed=not args.no_merge_seed)
  counts = {k: len(v) for k, v in res.items() if isinstance(v, list)}
  print(json.dumps({"out": str(args.out), "licence": "ODbL-1.0", "counts": counts}, indent=2))


if __name__ == "__main__":
  main()
