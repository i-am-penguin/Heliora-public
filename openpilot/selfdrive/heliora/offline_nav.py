"""
Offline-capable UAE router for Heliora.

Uses a compact OSM-derived waypoint graph (ODbL) so navigate-on-route still
works when Mapbox / comma nav is unreachable. When openpilot navd has a live
route, that route wins; this module is the offline fallback and the desire
mapper that feeds modeld / the lane-change planner.
"""
from __future__ import annotations

import gzip
import heapq
import itertools
import json
import math
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from openpilot.selfdrive.heliora.fsd_parity import desire_to_nav
from openpilot.selfdrive.heliora.uae_osm import haversine_m
from openpilot.selfdrive.navigation.route import ROUNDABOUT_HEADING_M, local_meters, roundabout_direction, roundabout_modifier

ROUNDABOUT_ARM_M = 60.0
ROUNDABOUT_WAYS = {"left": "turn left", "right": "turn right", "straight": "go straight on", "uturn": "make a U-turn"}
DEFAULT_GRAPH_PATH = Path(__file__).resolve().parent / "data" / "uae_nav_graph.json"
DEFAULT_GRAPH_GZ_PATH = Path(__file__).resolve().parent / "data" / "uae_nav_graph.json.gz"


@dataclass(frozen=True)
class NavNode:
  id: str
  lat: float
  lon: float
  name: str = ""
  kind: str = "junction"  # junction, highway, exit, roundabout, city


@dataclass(frozen=True)
class NavEdge:
  src: str
  dst: str
  distance_m: float
  speed_kph: float = 80.0
  name: str = ""
  maneuver_type: str = "continue"
  maneuver_modifier: str = "straight"
  lanes: tuple[str, ...] = ()
  bearing: float = 0.0
  shape: tuple[tuple[float, float], ...] = ()  # (lat, lon) of the bends on the way, where the graph has them
  roundabout: bool = False  # part of the circle


@dataclass
class RouteStep:
  node_id: str
  lat: float
  lon: float
  distance_m: float
  duration_s: float
  maneuver_type: str
  maneuver_modifier: str
  instruction: str
  name: str = ""
  shape: tuple[tuple[float, float], ...] = ()  # (lat, lon) of the bends before the next step


@dataclass
class RoutePlan:
  steps: list[RouteStep] = field(default_factory=list)
  distance_m: float = 0.0
  duration_s: float = 0.0
  geometry: list[tuple[float, float]] = field(default_factory=list)  # (lon, lat)

  @property
  def valid(self) -> bool:
    return len(self.steps) >= 2


class UAEOfflineRouter:
  def __init__(self, graph: dict[str, Any] | None = None):
    data = graph if graph is not None else load_graph()
    self.nodes: dict[str, NavNode] = {}
    self.adj: dict[str, list[NavEdge]] = {}
    self._grid: dict[tuple[int, int], list[str]] = {}
    self.restrictions: list[tuple[str, str, str]] = []  # (from, via, to) forbidden
    self._restrict_set: set[tuple[str, str, str]] = set()
    for n in data.get("nodes", []):
      node = NavNode(
        id=str(n["id"]),
        lat=float(n["lat"]),
        lon=float(n["lon"]),
        name=str(n.get("name", "")),
        kind=str(n.get("kind", "junction")),
      )
      self.nodes[node.id] = node
      self.adj.setdefault(node.id, [])
    for e in data.get("edges", []):
      src, dst = str(e["from"]), str(e["to"])
      if src not in self.nodes or dst not in self.nodes:
        continue
      dist = float(e.get("distance_m") or haversine_m(
        self.nodes[src].lat, self.nodes[src].lon, self.nodes[dst].lat, self.nodes[dst].lon,
      ))
      edge = NavEdge(
        src=src, dst=dst, distance_m=dist,
        speed_kph=float(e.get("speed_kph", 80.0)),
        name=str(e.get("name", "")),
        maneuver_type=str(e.get("maneuver_type", "continue")),
        maneuver_modifier=str(e.get("maneuver_modifier", "straight")),
        lanes=tuple(e.get("lanes") or ()),
        bearing=float(e.get("bearing", 0.0) or 0.0),
        shape=tuple((lat, lon) for lat, lon in e.get("shape", ())),
        roundabout=bool(e.get("roundabout", False)),
      )
      self.adj.setdefault(src, []).append(edge)
      if e.get("bidirectional", True):
        rev = NavEdge(
          src=dst, dst=src, distance_m=dist,
          speed_kph=edge.speed_kph, name=edge.name,
          maneuver_type="continue", maneuver_modifier="straight",
          lanes=edge.lanes,
          bearing=(edge.bearing + 180.0) % 360.0,
          shape=edge.shape[::-1], roundabout=edge.roundabout,
        )
        self.adj.setdefault(dst, []).append(rev)
    for r in data.get("restrictions", []):
      try:
        trip = (str(r["from"]), str(r["via"]), str(r["to"]))
        self.restrictions.append(trip)
        self._restrict_set.add(trip)
      except (KeyError, TypeError):
        continue
    self._index_grid()
    self._main_component = self._largest_weak_component()

  def _index_grid(self) -> None:
    self._grid = {}
    for n in self.nodes.values():
      key = (int(n.lat * 50), int(n.lon * 50))  # ~2 km cells
      self._grid.setdefault(key, []).append(n.id)

  def _largest_weak_component(self) -> set[str]:
    undirected: dict[str, set[str]] = {nid: set() for nid in self.nodes}
    for src, edges in self.adj.items():
      for e in edges:
        undirected.setdefault(src, set()).add(e.dst)
        undirected.setdefault(e.dst, set()).add(src)
    seen: set[str] = set()
    best: set[str] = set()
    for nid in self.nodes:
      if nid in seen or not undirected.get(nid):
        continue
      stack = [nid]
      comp: set[str] = set()
      seen.add(nid)
      while stack:
        u = stack.pop()
        comp.add(u)
        for v in undirected.get(u, ()):
          if v not in seen:
            seen.add(v)
            stack.append(v)
      if len(comp) > len(best):
        best = comp
    return best

  def nearest_candidates(self, lat: float, lon: float, k: int = 12) -> list[NavNode]:
    if len(self.nodes) > 2000:
      gi, gj = int(lat * 50), int(lon * 50)
      ids: list[str] = []
      for di in range(-2, 3):
        for dj in range(-2, 3):
          ids.extend(self._grid.get((gi + di, gj + dj), []))
      pool = [self.nodes[i] for i in ids] if ids else list(self.nodes.values())
    else:
      pool = list(self.nodes.values())
    ranked: list[tuple[float, NavNode]] = []
    for n in pool:
      if self._main_component and n.id not in self._main_component:
        continue
      if len(self.adj.get(n.id, [])) < 1:
        continue
      ranked.append((haversine_m(lat, lon, n.lat, n.lon), n))
    ranked.sort(key=lambda x: x[0])
    if not ranked:
      return []
    # Prefer a nearby junction, but never pull in a distant city just because
    # the fallback graph is small. A far candidate makes start and goal sets overlap.
    nearest_d = ranked[0][0]
    local = [item for item in ranked if item[0] <= nearest_d + 8000.0]
    local.sort(key=lambda x: (0 if len(self.adj.get(x[1].id, [])) >= 3 else 1, x[0]))
    return [n for _d, n in local[:k]]

  def nearest(self, lat: float, lon: float) -> NavNode | None:
    best = None
    best_d = float("inf")
    # Prefer well-connected junctions so a one-way stub does not trap the route
    if len(self.nodes) > 2000:
      gi, gj = int(lat * 50), int(lon * 50)
      candidates: list[str] = []
      for di in range(-2, 3):
        for dj in range(-2, 3):
          candidates.extend(self._grid.get((gi + di, gj + dj), []))
      pool = [self.nodes[i] for i in candidates] if candidates else list(self.nodes.values())
    else:
      pool = list(self.nodes.values())
    ranked: list[tuple[float, NavNode]] = []
    for n in pool:
      if self._main_component and n.id not in self._main_component:
        continue
      if not self.adj.get(n.id):
        continue
      ranked.append((haversine_m(lat, lon, n.lat, n.lon), n))
    ranked.sort(key=lambda x: x[0])
    for dist_m, n in ranked[:25]:
      if len(self.adj.get(n.id, [])) >= 2 or dist_m > 250.0:
        return n
    if ranked:
      return ranked[0][1]
    for n in pool:
      d = haversine_m(lat, lon, n.lat, n.lon)
      if d < best_d:
        best_d = d
        best = n
    return best

  def _search(self, start_id: str, goal_ids: set[str]) -> tuple[str | None, dict[str, tuple[str, NavEdge]]]:
    """Dijkstra. Returns the first goal reached, if any, and the way back from every node visited."""
    dist: dict[str, float] = {start_id: 0.0}
    prev: dict[str, tuple[str, NavEdge]] = {}
    pq: list[tuple[float, str]] = [(0.0, start_id)]
    while pq:
      d, u = heapq.heappop(pq)
      if d > dist.get(u, float("inf")):
        continue
      # A start node can also appear in the goal candidate list on a compact
      # graph. Arriving there with zero travel is not the destination.
      if u in goal_ids and (d > 1.0 or u != start_id):
        return u, prev
      prev_node = prev[u][0] if u in prev else None
      for edge in self.adj.get(u, []):
        if prev_node is not None and (prev_node, u, edge.dst) in self._restrict_set:
          continue
        nd = d + edge.distance_m
        if nd < dist.get(edge.dst, float("inf")):
          dist[edge.dst] = nd
          prev[edge.dst] = (u, edge)
          heapq.heappush(pq, (nd, edge.dst))
    return None, prev

  def route(self, start_lat: float, start_lon: float, dest_lat: float, dest_lon: float) -> RoutePlan:
    starts = self.nearest_candidates(start_lat, start_lon) or ([self.nearest(start_lat, start_lon)] if self.nearest(start_lat, start_lon) else [])
    goals = self.nearest_candidates(dest_lat, dest_lon) or ([self.nearest(dest_lat, dest_lon)] if self.nearest(dest_lat, dest_lon) else [])
    starts = [s for s in starts if s is not None]
    goals = [g for g in goals if g is not None]
    if not starts or not goals:
      return RoutePlan()
    goal_ids = {g.id for g in goals}
    start = starts[0]
    goal = goals[0]
    if start.id == goal.id:
      step = RouteStep(start.id, start.lat, start.lon, 0.0, 0.0, "arrive", "straight", "Arrive", start.name)
      return RoutePlan(steps=[step], geometry=[(start.lon, start.lat)])

    # Seed one start at a time, nearest first. Seeding every candidate marks nearby goal
    # nodes as already reached when the compact graph's candidate sets overlap.
    reached_goal = None
    dead_ends: set[str] = set()
    for start in starts:
      if start.id in dead_ends:
        continue
      reached_goal, prev = self._search(start.id, goal_ids)
      if reached_goal is not None:
        break
      # The nearest node can be a service road or car park with no way out to the goal
      dead_ends |= {start.id, *prev}

    if reached_goal is None:
      return RoutePlan()
    goal = self.nodes[reached_goal]

    # reconstruct
    chain: list[tuple[str, NavEdge | None]] = []
    cur = goal.id
    chain.append((cur, None))
    while cur != start.id:
      p, edge = prev[cur]
      chain.append((p, edge))
      cur = p
    chain.reverse()
    start = self.nodes[chain[0][0]]

    steps: list[RouteStep] = []
    geom: list[tuple[float, float]] = []
    total_d = 0.0
    total_t = 0.0
    prev_bearing: float | None = None
    for _i, (nid, edge) in enumerate(chain):
      node = self.nodes[nid]
      geom.append((node.lon, node.lat))
      if edge is None:
        steps.append(RouteStep(nid, node.lat, node.lon, 0.0, 0.0, "arrive", "straight",
                               f"Arrive at {node.name or 'destination'}", node.name))
        continue
      speed = max(edge.speed_kph, 10.0) * (1.0 / 3.6)
      dur = edge.distance_m / speed
      total_d += edge.distance_m
      total_t += dur
      mtype, mmod = edge.maneuver_type, edge.maneuver_modifier
      if prev_bearing is not None and edge.bearing:
        delta = (edge.bearing - prev_bearing + 540.0) % 360.0 - 180.0
        if abs(delta) > 150:
          mtype, mmod = "turn", "uturn"
        elif delta > 40:
          mtype, mmod = "turn", "right"
        elif delta < -40:
          mtype, mmod = "turn", "left"
        elif delta > 25:
          mtype, mmod = "fork", "slight right"
        elif delta < -25:
          mtype, mmod = "fork", "slight left"
      prev_bearing = edge.bearing if edge.bearing else prev_bearing
      instr = _instruction(replace(edge, maneuver_type=mtype, maneuver_modifier=mmod), self.nodes[edge.dst])
      steps.append(RouteStep(
        nid, node.lat, node.lon, edge.distance_m, dur,
        mtype, mmod, instr, edge.name or node.name, edge.shape,
      ))
    self._mark_roundabouts(steps, [edge is not None and edge.roundabout for _nid, edge in chain])
    return RoutePlan(steps=steps, distance_m=total_d, duration_s=total_t, geometry=geom)

  def _mark_roundabouts(self, steps: list[RouteStep], circle: list[bool]) -> None:
    """
    Give each roundabout one maneuver at the entry, towards the exit, and one at the exit, as Mapbox does.
    circle[i] tells whether steps[i] drives on the circle. The bends of the circle itself are not turns.
    """
    runs = [(i, next(j for j in range(i, len(steps)) if not circle[j])) for i in range(len(steps)) if circle[i] and (i == 0 or not circle[i - 1])]
    for n, (enter, leave) in enumerate(runs):
      since = runs[n - 1][1] if n else 0
      until = runs[n + 1][0] if n + 1 < len(runs) else len(steps) - 1
      # The arms split just before the circle and join just after it. That is no fork.
      for near in (_within(steps, enter, since, -1), _within(steps, leave, until, 1)):
        for i in near:
          if steps[i].maneuver_type == "fork":
            _set_maneuver(steps[i], "continue", "straight", f"Continue on {steps[i].name or 'road'}")
      for i in range(enter, leave):
        _set_maneuver(steps[i], "continue", "straight", "Continue in the roundabout")
      way = "straight"
      if since < enter and leave < until:
        before, after = _points(steps, since, enter), _points(steps, leave, until)
        way = _way_through(self._circle(steps[enter].node_id), before, after) or roundabout_modifier(before, after) or way
      road = f" onto {steps[leave].name}" if steps[leave].name and steps[leave].maneuver_type != "arrive" else ""
      if enter > 0:
        _set_maneuver(steps[enter], "roundabout", way, f"At the roundabout, {ROUNDABOUT_WAYS[way]}{road}")
      if steps[leave].maneuver_type != "arrive":
        _set_maneuver(steps[leave], "exit roundabout", "right", f"Leave the roundabout{road}")

  def _circle(self, start: str) -> list[tuple[float, float]]:
    """(lon, lat) once around the roundabout from a node on it, or nothing when the map has no full circle."""
    points: list[tuple[float, float]] = []
    seen: set[str] = set()
    at = start
    while at not in seen:
      seen.add(at)
      edge = next((e for e in self.adj.get(at, []) if e.roundabout), None)
      if edge is None:
        return []
      points += [(lon, lat) for lat, lon in ((self.nodes[at].lat, self.nodes[at].lon), *edge.shape)]
      at = edge.dst
    return points if at == start else []

  def instruction_at(self, plan: RoutePlan, lat: float, lon: float) -> dict[str, Any]:
    """Return a navInstruction-like dict for the next maneuver that needs the driver or a lane."""
    if not plan.valid:
      return {"valid": False}
    seg, along, distances = _locate(plan, lat, lon)
    nxt_i = next((i for i in range(seg + 1, len(plan.steps)) if is_maneuver(plan.steps[i])), len(plan.steps) - 1)
    nxt = plan.steps[nxt_i]
    left = plan.steps[seg].distance_m * (1.0 - along / max(distances[seg], 1.0))
    left_s = plan.steps[seg].duration_s * (1.0 - along / max(distances[seg], 1.0))
    return {
      "valid": True,
      "maneuverPrimaryText": nxt.instruction,
      "maneuverType": nxt.maneuver_type,
      "maneuverModifier": nxt.maneuver_modifier,
      "maneuverDistance": left + sum(s.distance_m for s in plan.steps[seg + 1:nxt_i]),
      "distanceRemaining": left + sum(s.distance_m for s in plan.steps[seg + 1:]),
      "timeRemaining": left_s + sum(s.duration_s for s in plan.steps[seg + 1:]),
      "desire": desire_to_nav(nxt.maneuver_type, nxt.maneuver_modifier),
      "stepIndex": seg,
    }


def _way_through(circle: list[tuple[float, float]], before: list[tuple[float, float]], after: list[tuple[float, float]]) -> str | None:
  """Direction from the arms' positions around the circle. Unlike their headings, a wide split does not change it much."""
  if not circle or len(before) < 2 or len(after) < 2:
    return None
  points = local_meters(circle, circle[0])
  center = (points.min(axis=0) + points.max(axis=0)) / 2.0
  radius = float(np.linalg.norm(points - center, axis=1).max())
  headings = []
  for arm in (before[::-1], after):
    path = local_meters(arm, circle[0]) - center
    reached = np.flatnonzero(np.linalg.norm(path, axis=1) >= radius + ROUNDABOUT_HEADING_M)
    if not len(reached):
      return None
    # Where the arm passes that distance, rather than its next bend, which can be far away
    i = int(reached[0])
    a, b = path[max(i - 1, 0)], path[i]
    da, db = np.linalg.norm(a), np.linalg.norm(b)
    f = (radius + ROUNDABOUT_HEADING_M - da) / max(db - da, 1e-6) if i else 1.0
    east, north = a + min(max(f, 0.0), 1.0) * (b - a)
    headings.append(math.degrees(math.atan2(east, north)))
  return roundabout_direction((headings[1] - headings[0] + 360.0) % 360.0 - 180.0)


def _within(steps: list[RouteStep], node: int, end: int, direction: int) -> list[int]:
  """Steps whose maneuver is at most ROUNDABOUT_ARM_M from a node, towards `end` and without that node or `end` itself."""
  found, distance, i = [], 0.0, node
  while i + direction != end and 0 < i + direction < len(steps):
    distance += steps[i if direction > 0 else i - 1].distance_m
    i += direction
    if distance > ROUNDABOUT_ARM_M:
      break
    found.append(i)
  return found


def _set_maneuver(step: RouteStep, maneuver_type: str, modifier: str, instruction: str) -> None:
  step.maneuver_type, step.maneuver_modifier, step.instruction = maneuver_type, modifier, instruction


def _points(steps: list[RouteStep], first: int, last: int) -> list[tuple[float, float]]:
  """(lon, lat) along the route from one step's node to another's."""
  points = [point for step in steps[first:last] for point in ((step.lat, step.lon), *step.shape)]
  return [(lon, lat) for lat, lon in (*points, (steps[last].lat, steps[last].lon))]


def is_maneuver(step: RouteStep) -> bool:
  """False for graph nodes the route just runs through."""
  if step.maneuver_type == "arrive":
    return True
  return step.maneuver_type not in ("continue", "new name", "") or step.maneuver_modifier not in ("straight", "")


def _locate(plan: RoutePlan, lat: float, lon: float) -> tuple[int, float, list[float]]:
  """(step whose leg is nearest, meters along that leg, straight leg lengths). steps[i] leads from node i to node i + 1."""
  kx, ky = 111195.0 * math.cos(math.radians(lat)), 111195.0
  pts = [((s.lon - lon) * kx, (s.lat - lat) * ky) for s in plan.steps]
  best, best_d, best_along, lengths = 0, float("inf"), 0.0, []
  for i, ((ax, ay), (bx, by)) in enumerate(itertools.pairwise(pts)):
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    lengths.append(length)
    f = min(1.0, max(0.0, -(ax * dx + ay * dy) / (length * length))) if length > 0.0 else 0.0
    d = math.hypot(ax + f * dx, ay + f * dy)
    if d < best_d:
      best, best_d, best_along = i, d, f * length
  return best, best_along, lengths


def maneuver_legs(plan: RoutePlan) -> list[tuple[list[RouteStep], RouteStep]]:
  """Group the plan into (steps driven, maneuver at the end of them), the way Mapbox lists route steps."""
  legs: list[tuple[list[RouteStep], RouteStep]] = []
  current: list[RouteStep] = []
  for i, step in enumerate(plan.steps):
    if i > 0 and is_maneuver(step) and current:
      legs.append((current, step))
      current = []
    current.append(step)
  return legs


def _instruction(edge: NavEdge, dest: NavNode) -> str:
  mod = edge.maneuver_modifier.replace("_", " ")
  road = edge.name or dest.name or "road"
  if edge.maneuver_type == "arrive":
    return f"Arrive at {dest.name or 'destination'}"
  if edge.maneuver_type in ("off ramp", "exit"):
    return f"Take the exit onto {road}"
  if "roundabout" in edge.maneuver_type:
    return f"Enter the roundabout, then {mod} onto {road}"
  if edge.maneuver_type == "turn":
    return f"Turn {mod} onto {road}"
  if edge.maneuver_type == "fork":
    return f"Keep {mod} at the fork onto {road}"
  if edge.maneuver_type == "merge":
    return f"Merge {mod} onto {road}"
  return f"Continue on {road}"


def load_graph(path: str | Path | None = None) -> dict[str, Any]:
  if path is not None:
    target = Path(path)
    if not target.exists():
      return {"nodes": [], "edges": []}
    if target.suffix == ".gz" or str(target).endswith(".json.gz"):
      with gzip.open(target, "rt", encoding="utf-8") as f:
        return json.load(f)
    with target.open("r", encoding="utf-8") as f:
      return json.load(f)
  if DEFAULT_GRAPH_GZ_PATH.exists():
    try:
      with gzip.open(DEFAULT_GRAPH_GZ_PATH, "rt", encoding="utf-8") as f:
        return json.load(f)
    except (OSError, EOFError, json.JSONDecodeError):
      # A Git LFS pointer is not a gzip graph. Fall back to the JSON graph.
      pass
  if DEFAULT_GRAPH_PATH.exists():
    with DEFAULT_GRAPH_PATH.open("r", encoding="utf-8") as f:
      return json.load(f)
  return {"nodes": [], "edges": []}


@cache
def shared_router() -> UAEOfflineRouter:
  """One router per process. The full graph takes seconds and hundreds of megabytes to load, and does not change."""
  return UAEOfflineRouter()


def mapbox_steps_to_desire(maneuver_type: str, modifier: str) -> str:
  return desire_to_nav(maneuver_type, modifier)
