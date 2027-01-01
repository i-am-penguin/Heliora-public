#!/usr/bin/env python3
"""List the stop and give way signs of the UAE and the heading of the traffic they are for, from an OSM PBF extract.

  curl -Lo uae.osm.pbf https://download.openstreetmap.fr/extracts/asia/united_arab_emirates-latest.osm.pbf
  build_stop_signs.py --pbf uae.osm.pbf --out openpilot/selfdrive/heliora/data/uae_stop_signs.json

Licence: © OpenStreetMap contributors, ODbL 1.0.
https://www.openstreetmap.org/copyright
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import osmium

from tools.heliora_nav.build_uae_graph import UAE_BBOX

DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link", "trunk_link", "primary_link", "secondary_link",
            "tertiary_link", "unclassified", "residential", "living_street", "service"}
HEADING_OVER_M = 15.0  # the road's direction is taken over this length before the sign
JUNCTION_M = 40.0      # a stop line is this close to the junction it is for

Point = tuple[float, float]


class Signs(osmium.SimpleHandler):
  def __init__(self, kind: str) -> None:
    super().__init__()
    self.kind = kind  # "stop" or "give_way"
    self.found: dict[int, dict[str, str]] = {}

  def node(self, n) -> None:
    if (n.tags.get("highway") == self.kind or n.tags.get("traffic_sign", "").lower() == self.kind) and n.location.valid():
      if UAE_BBOX[0] <= n.location.lat <= UAE_BBOX[2] and UAE_BBOX[1] <= n.location.lon <= UAE_BBOX[3]:
        self.found[n.id] = dict(n.tags)


class Roads(osmium.SimpleHandler):
  """Which roads have such a sign on them, and how many roads meet at each of their nodes."""

  def __init__(self, signs: dict[int, dict[str, str]]) -> None:
    super().__init__()
    self.signs = signs
    self.uses: dict[int, int] = defaultdict(int)
    self.with_sign: list[tuple[list[int], list[Point], str]] = []

  def way(self, w) -> None:
    if w.tags.get("highway") not in DRIVABLE:
      return
    ids = [n.ref for n in w.nodes]
    for i, ref in enumerate(ids):
      self.uses[ref] += 1 if i in (0, len(ids) - 1) else 2
    if any(ref in self.signs for ref in ids) and all(n.location.valid() for n in w.nodes):
      oneway = "yes" if w.tags.get("junction") == "roundabout" else w.tags.get("oneway", "no")
      self.with_sign.append((ids, [(n.location.lat, n.location.lon) for n in w.nodes], oneway))


def meters(a: Point, b: Point) -> Point:
  """East and north from a to b."""
  return (b[1] - a[1]) * 111320.0 * math.cos(math.radians(a[0])), (b[0] - a[0]) * 111320.0


def heading_into(points: list[Point], index: int, step: int) -> float | None:
  """Compass heading of a car that arrives at points[index] while its index changes by ``step``."""
  here, back = points[index], index - step
  while 0 <= back < len(points):
    east, north = meters(points[back], here)
    if math.hypot(east, north) >= HEADING_OVER_M or not 0 <= back - step < len(points):
      return math.degrees(math.atan2(east, north)) % 360.0
    back -= step
  return None


def junction_distance(ids: list[int], points: list[Point], index: int, step: int, uses: dict[int, int]) -> float:
  total, i = 0.0, index
  while 0 <= i + step < len(points):
    total += math.hypot(*meters(points[i], points[i + step]))
    i += step
    if uses[ids[i]] >= 3:
      return total
  return math.inf


def directions(tags: dict[str, str], oneway: str, ahead: float, behind: float) -> list[int]:
  """1 for traffic along the road's own direction, -1 against it. Empty if the map does not tell."""
  if oneway in ("yes", "1", "true"):
    return [1]
  if oneway == "-1":
    return [-1]
  tagged = tags.get("direction") or tags.get("traffic_sign:direction") or ""
  if tagged in ("forward", "backward", "both"):
    return {"forward": [1], "backward": [-1], "both": [1, -1]}[tagged]
  if min(ahead, behind) > JUNCTION_M or abs(ahead - behind) < 5.0:
    return []
  return [1] if ahead < behind else [-1]


def build(pbf: str, kind: str) -> list[list[float]]:
  signs = Signs(kind)
  signs.apply_file(pbf)
  roads = Roads(signs.found)
  roads.apply_file(pbf, locations=True)
  out = set()
  for ids, points, oneway in roads.with_sign:
    for i, ref in enumerate(ids):
      if ref not in signs.found:
        continue
      ahead, behind = (junction_distance(ids, points, i, step, roads.uses) for step in (1, -1))
      for step in directions(signs.found[ref], oneway, ahead, behind):
        heading = heading_into(points, i, step)
        if heading is not None:
          out.add((round(points[i][0], 6), round(points[i][1], 6), round(heading)))
  return [list(row) for row in sorted(out)]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--pbf", required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  rows, give_way = build(args.pbf, "stop"), build(args.pbf, "give_way")
  meta = {"licence": "ODbL-1.0", "attribution": "© OpenStreetMap contributors (https://www.openstreetmap.org/copyright)",
          "columns": ["lat", "lon", "heading of the traffic it is for"]}
  args.out.write_text(json.dumps({"metadata": meta, "stop_signs": rows, "give_way_signs": give_way}, ensure_ascii=False, separators=(",", ":")) + "\n")
  print(f"{len(rows)} stop signs, {len(give_way)} give way signs")


if __name__ == "__main__":
  main()
