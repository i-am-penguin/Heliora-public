"""
Offline-capable UAE router for Heliora.

Uses a compact OSM-derived waypoint graph (ODbL) so navigate-on-route still
works when Mapbox / comma nav is unreachable. When openpilot navd has a live
route, that route wins; this module is the offline fallback and the desire
mapper that feeds modeld / the lane-change planner.
"""
from __future__ import annotations

import heapq
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openpilot.selfdrive.heliora.fsd_parity import desire_to_nav
from openpilot.selfdrive.heliora.uae_osm import haversine_m

DEFAULT_GRAPH_PATH = Path(__file__).resolve().parent / "data" / "uae_nav_graph.json"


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
      )
      self.adj.setdefault(src, []).append(edge)
      if e.get("bidirectional", True):
        rev = NavEdge(
          src=dst, dst=src, distance_m=dist,
          speed_kph=edge.speed_kph, name=edge.name,
          maneuver_type="continue", maneuver_modifier="straight",
          lanes=edge.lanes,
        )
        self.adj.setdefault(dst, []).append(rev)

  def nearest(self, lat: float, lon: float) -> NavNode | None:
    best = None
    best_d = float("inf")
    for n in self.nodes.values():
      d = haversine_m(lat, lon, n.lat, n.lon)
      if d < best_d:
        best_d = d
        best = n
    return best

  def route(self, start_lat: float, start_lon: float, dest_lat: float, dest_lon: float) -> RoutePlan:
    start = self.nearest(start_lat, start_lon)
    goal = self.nearest(dest_lat, dest_lon)
    if start is None or goal is None:
      return RoutePlan()
    if start.id == goal.id:
      step = RouteStep(start.id, start.lat, start.lon, 0.0, 0.0, "arrive", "straight", "Arrive", start.name)
      return RoutePlan(steps=[step], geometry=[(start.lon, start.lat)])

    dist: dict[str, float] = {start.id: 0.0}
    prev: dict[str, tuple[str, NavEdge]] = {}
    pq: list[tuple[float, str]] = [(0.0, start.id)]
    while pq:
      d, u = heapq.heappop(pq)
      if d > dist.get(u, float("inf")):
        continue
      if u == goal.id:
        break
      for edge in self.adj.get(u, []):
        nd = d + edge.distance_m
        if nd < dist.get(edge.dst, float("inf")):
          dist[edge.dst] = nd
          prev[edge.dst] = (u, edge)
          heapq.heappush(pq, (nd, edge.dst))

    if goal.id not in prev and start.id != goal.id:
      return RoutePlan()

    # reconstruct
    chain: list[tuple[str, NavEdge | None]] = []
    cur = goal.id
    chain.append((cur, None))
    while cur != start.id:
      p, edge = prev[cur]
      chain.append((p, edge))
      cur = p
    chain.reverse()

    steps: list[RouteStep] = []
    geom: list[tuple[float, float]] = []
    total_d = 0.0
    total_t = 0.0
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
      instr = _instruction(edge, self.nodes[edge.dst])
      steps.append(RouteStep(
        nid, node.lat, node.lon, edge.distance_m, dur,
        edge.maneuver_type, edge.maneuver_modifier, instr, edge.name or node.name,
      ))
    return RoutePlan(steps=steps, distance_m=total_d, duration_s=total_t, geometry=geom)

  def instruction_at(self, plan: RoutePlan, lat: float, lon: float) -> dict[str, Any]:
    """Return a navInstruction-like dict for the next maneuver."""
    if not plan.valid:
      return {"valid": False}
    # pick the closest upcoming step
    best_i = 0
    best_d = float("inf")
    for i, step in enumerate(plan.steps):
      d = haversine_m(lat, lon, step.lat, step.lon)
      if d < best_d:
        best_d = d
        best_i = i
    nxt = plan.steps[min(best_i + 1, len(plan.steps) - 1)] if best_i + 1 < len(plan.steps) else plan.steps[-1]
    remaining = sum(s.distance_m for s in plan.steps[best_i:])
    desire = desire_to_nav(nxt.maneuver_type, nxt.maneuver_modifier)
    return {
      "valid": True,
      "maneuverPrimaryText": nxt.instruction,
      "maneuverType": nxt.maneuver_type,
      "maneuverModifier": nxt.maneuver_modifier,
      "maneuverDistance": haversine_m(lat, lon, nxt.lat, nxt.lon),
      "distanceRemaining": remaining,
      "timeRemaining": sum(s.duration_s for s in plan.steps[best_i:]),
      "desire": desire,
      "stepIndex": best_i,
    }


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
  target = Path(path) if path is not None else DEFAULT_GRAPH_PATH
  if not target.exists():
    return {"nodes": [], "edges": []}
  with target.open("r", encoding="utf-8") as f:
    return json.load(f)


def mapbox_steps_to_desire(maneuver_type: str, modifier: str) -> str:
  return desire_to_nav(maneuver_type, modifier)
