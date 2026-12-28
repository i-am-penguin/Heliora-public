#!/usr/bin/env python3
"""Build a compact routable UAE driving graph from an OSM PBF extract that covers the UAE.

  curl -Lo uae.osm.pbf https://download.openstreetmap.fr/extracts/asia/united_arab_emirates-latest.osm.pbf
  curl -Lo uae_border.osm https://api.openstreetmap.org/api/0.6/relation/307763/full
  build_uae_graph.py --pbf uae.osm.pbf --border uae_border.osm --out openpilot/selfdrive/heliora/data/uae_nav_graph.json.gz

Licence: © OpenStreetMap contributors, ODbL 1.0.
https://www.openstreetmap.org/copyright
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import osmium

UAE_BBOX = (22.60, 51.50, 26.20, 56.50)  # min_lat, min_lon, max_lat, max_lon

MOTORABLE = {
  "motorway", "motorway_link", "trunk", "trunk_link",
  "primary", "primary_link", "secondary", "secondary_link",
  "tertiary", "tertiary_link",
}
# Residential / unclassified are added only inside the dense city boxes below
# so the comma four graph stays compact while still routing real city turns.
ROUNDABOUT = ("roundabout", "circular")
CITY_LOCAL = {"unclassified", "residential", "living_street"}
AL_AIN_BOX = (24.00, 55.45, 24.45, 55.95)
CITY_BOXES = (
  AL_AIN_BOX,
  (24.95, 55.05, 25.35, 55.55),  # Dubai
  (24.30, 54.30, 24.60, 54.75),  # Abu Dhabi
  (25.28, 55.35, 25.42, 55.55),  # Sharjah
)

DEFAULT_SPEED = {
  "motorway": 120, "motorway_link": 60, "trunk": 100, "trunk_link": 50,
  "primary": 80, "primary_link": 40, "secondary": 60, "secondary_link": 40,
  "tertiary": 50, "tertiary_link": 30, "unclassified": 40, "residential": 40,
  "living_street": 20,
}


def _in_uae(lat: float, lon: float) -> bool:
  return UAE_BBOX[0] <= lat <= UAE_BBOX[2] and UAE_BBOX[1] <= lon <= UAE_BBOX[3]


def _in_city(lat: float, lon: float) -> bool:
  return any(a <= lat <= c and b <= lon <= d for a, b, c, d in CITY_BOXES)


def _in_box(box: tuple[float, float, float, float], lat: float, lon: float) -> bool:
  return box[0] <= lat <= box[2] and box[1] <= lon <= box[3]


def _simplify(points: list[tuple[float, float]], tolerance_m: float = 3.0) -> list[tuple[float, float]]:
  """The bends between the first and last point that a straight line would miss by more than the tolerance."""
  (lat0, lon0), (lat1, lon1) = points[0], points[-1]
  kx = 111320.0 * math.cos(math.radians(lat0))
  dx, dy = (lon1 - lon0) * kx, (lat1 - lat0) * 111320.0
  worst, index = tolerance_m, 0
  for i, (lat, lon) in enumerate(points[1:-1], 1):
    x, y = (lon - lon0) * kx, (lat - lat0) * 111320.0
    t = min(1.0, max(0.0, (x * dx + y * dy) / max(dx * dx + dy * dy, 1e-9)))
    off = math.hypot(x - t * dx, y - t * dy)
    if off > worst:
      worst, index = off, i
  if not index:
    return []
  return [*_simplify(points[:index + 1], tolerance_m), points[index], *_simplify(points[index:], tolerance_m)]


class BorderHandler(osmium.SimpleHandler):
  """The outline of the UAE. Al Ain runs into Al Buraimi in Oman, and a route must not cross that border."""

  def __init__(self):
    super().__init__()
    self.rings: list[list[tuple[float, float]]] = []  # outer and inner alike, for the even-odd rule

  def area(self, a):
    if a.tags.get("ISO3166-1") != "AE":
      return
    for outer in a.outer_rings():
      for ring in (outer, *a.inner_rings(outer)):
        self.rings.append([(n.lat, n.lon) for n in ring])

  def contains(self, lat: float, lon: float) -> bool:
    inside = False
    for ring in self.rings:
      for (lat0, lon0), (lat1, lon1) in itertools.pairwise(ring):
        if (lat0 > lat) != (lat1 > lat) and lon < lon0 + (lat - lat0) * (lon1 - lon0) / (lat1 - lat0):
          inside = not inside
    return inside


def _speed(tags) -> float:
  raw = tags.get("maxspeed")
  if raw:
    digits = "".join(ch for ch in str(raw) if ch.isdigit())
    if digits:
      v = float(digits)
      if 10 <= v <= 160:
        return v
  return float(DEFAULT_SPEED.get(tags.get("highway", ""), 40))


def _oneway(tags) -> int:
  ow = (tags.get("oneway") or "").lower()
  if ow in ("yes", "true", "1"):
    return 1
  if ow in ("-1", "reverse"):
    return -1
  if tags.get("junction") == "roundabout":
    return 1
  if tags.get("highway") in ("motorway", "motorway_link"):
    return 1
  return 0


def _haversine(lat1, lon1, lat2, lon2) -> float:
  r = 6371000.0
  p1, p2 = math.radians(lat1), math.radians(lat2)
  dp = math.radians(lat2 - lat1)
  dl = math.radians(lon2 - lon1)
  a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
  return 2 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def _bearing(lat1, lon1, lat2, lon2) -> float:
  p1, p2 = math.radians(lat1), math.radians(lat2)
  dl = math.radians(lon2 - lon1)
  y = math.sin(dl) * math.cos(p2)
  x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
  return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


class WayHandler(osmium.SimpleHandler):
  def __init__(self, border: BorderHandler):
    super().__init__()
    self.border = border
    self.ways: list[tuple[int, list[tuple[int, float, float]], dict]] = []
    self.restrictions: list[dict] = []

  def way(self, w):
    hw = w.tags.get("highway")
    if hw not in MOTORABLE and hw not in CITY_LOCAL:
      return
    pts = []
    for n in w.nodes:
      if not n.location.valid():
        return
      lat, lon = n.location.lat, n.location.lon
      pts.append((n.ref, lat, lon))
    if len(pts) < 2:
      return
    if not any(_in_uae(lat, lon) for _i, lat, lon in pts):
      return
    if hw in CITY_LOCAL and not any(_in_city(lat, lon) for _i, lat, lon in pts):
      return
    if hw in CITY_LOCAL and w.tags.get("access") in ("no", "private") and any(_in_box(AL_AIN_BOX, lat, lon) for _i, lat, lon in pts):
      return  # farm, palace and compound streets
    tags = {k: w.tags.get(k) for k in ("highway", "name", "maxspeed", "oneway", "junction") if k in w.tags}
    # Cut the way where it leaves the country
    runs: list[list[tuple[int, float, float]]] = [[]]
    for p in pts:
      if _in_box(AL_AIN_BOX, p[1], p[2]) and not self.border.contains(p[1], p[2]):
        runs.append([])
      else:
        runs[-1].append(p)
    self.ways.extend((w.id, run, tags) for run in runs if len(run) >= 2)

  def relation(self, r):
    if r.tags.get("type") != "restriction":
      return
    kind = r.tags.get("restriction") or r.tags.get("restriction:motorcar") or ""
    if not str(kind).startswith("no_"):
      return
    frm = via = to = None
    for m in r.members:
      if m.role == "from" and m.type == "w":
        frm = m.ref
      elif m.role == "via" and m.type == "n":
        via = m.ref
      elif m.role == "to" and m.type == "w":
        to = m.ref
    if frm and via and to:
      self.restrictions.append({"from_way": int(frm), "via": int(via), "to_way": int(to)})


def build(pbf: Path, border_file: Path) -> dict:
  border = BorderHandler()
  border.apply_file(str(border_file))
  if not border.rings:
    raise ValueError("No UAE outline in the border file")
  h = WayHandler(border)
  h.apply_file(str(pbf), locations=True)

  uses: dict[int, int] = defaultdict(int)
  coords: dict[int, tuple[float, float]] = {}
  for _wid, pts, _tags in h.ways:
    for nid, lat, lon in pts:
      uses[nid] += 1
      coords[nid] = (lat, lon)
    uses[pts[0][0]] += 1
    uses[pts[-1][0]] += 1

  keep = {nid for nid, c in uses.items() if c >= 2 and nid in coords and _in_uae(*coords[nid])}

  nodes = []
  for nid in sorted(keep):
    lat, lon = coords[nid]
    nodes.append({"id": str(nid), "lat": round(lat, 6), "lon": round(lon, 6), "name": "", "kind": "junction"})

  edges = []
  way_kept: dict[int, list[int]] = {}
  # Roundabouts need the direction of the roads into and out of them
  circles = {nid for _wid, pts, tags in h.ways if tags.get("junction") in ROUNDABOUT for nid, _lat, _lon in pts}
  for wid, pts, tags in h.ways:
    at = [i for i, p in enumerate(pts) if p[0] in keep]  # by position, since a roundabout has its first node twice
    kept = [pts[i][0] for i in at]
    if len(kept) < 2:
      continue
    way_kept[wid] = kept
    speed = _speed(tags)
    name = tags.get("name") or ""
    hw = tags.get("highway") or ""
    ow = _oneway(tags)
    for ia, ib in itertools.pairwise(at):
      a, b = pts[ia][0], pts[ib][0]
      dist = 0.0
      for i in range(ia, ib):
        dist += _haversine(pts[i][1], pts[i][2], pts[i + 1][1], pts[i + 1][2])
      if a == b:
        continue
      brg = _bearing(coords[a][0], coords[a][1], coords[b][0], coords[b][1])
      mtype, mmod = ("off ramp", "slight right") if str(hw).endswith("_link") else ("continue", "straight")
      base = {
        "distance_m": max(0.1, round(dist, 1)),
        "speed_kph": speed,
        "name": name,
        "maneuver_type": mtype,
        "maneuver_modifier": mmod,
        "bearing": round(brg, 1),
      }
      if tags.get("junction") in ROUNDABOUT:
        base["roundabout"] = True
      if a in circles or b in circles or any(_in_box(AL_AIN_BOX, lat, lon) for _i, lat, lon in (pts[ia], pts[ib])):
        shape = [(round(lat, 6), round(lon, 6)) for lat, lon in _simplify([(lat, lon) for _i, lat, lon in pts[ia:ib + 1]])]
        if shape:
          base["shape"] = shape if ow >= 0 else shape[::-1]
      if ow >= 0:
        edges.append({"from": str(a), "to": str(b), "bidirectional": ow == 0, **base})
      if ow < 0:
        edges.append({"from": str(b), "to": str(a), "bidirectional": False, **base,
                      "bearing": round((brg + 180.0) % 360.0, 1)})

  restrictions = []
  for r in h.restrictions:
    via = r["via"]
    if via not in keep:
      continue
    frm_nodes = way_kept.get(r["from_way"])
    to_nodes = way_kept.get(r["to_way"])
    if not frm_nodes or not to_nodes or via not in frm_nodes or via not in to_nodes:
      continue
    fi = frm_nodes.index(via)
    ti = to_nodes.index(via)
    prev_n = frm_nodes[fi - 1] if fi > 0 else (frm_nodes[fi + 1] if fi + 1 < len(frm_nodes) else None)
    next_n = to_nodes[ti + 1] if ti + 1 < len(to_nodes) else (to_nodes[ti - 1] if ti > 0 else None)
    if prev_n is None or next_n is None:
      continue
    restrictions.append({"from": str(prev_n), "via": str(via), "to": str(next_n)})

  return {
    "metadata": {
      "licence": "ODbL-1.0",
      "attribution": "© OpenStreetMap contributors (https://www.openstreetmap.org/copyright)",
      "source": f"{pbf.name}, {osmium.io.Reader(str(pbf)).header().get('osmosis_replication_timestamp') or 'undated'}",
      "nodes": len(nodes),
      "edges": len(edges),
      "restrictions": len(restrictions),
    },
    "nodes": nodes,
    "edges": edges,
    "restrictions": restrictions,
  }


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--pbf", required=True)
  ap.add_argument("--border", required=True)
  ap.add_argument("--out", default="openpilot/selfdrive/heliora/data/uae_nav_graph.json.gz")
  args = ap.parse_args()
  graph = build(Path(args.pbf), Path(args.border))
  out = Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  data = json.dumps(graph, separators=(",", ":")).encode("utf-8")
  out.write_bytes(gzip.compress(data, mtime=0) if out.suffix == ".gz" else data)
  print(
    f"wrote {out} nodes={graph['metadata']['nodes']} edges={graph['metadata']['edges']} "
    + f"restrictions={graph['metadata']['restrictions']} bytes={out.stat().st_size}"
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
