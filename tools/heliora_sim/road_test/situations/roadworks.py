"""Roadworks, cones and things that lie on the road."""
from __future__ import annotations

from typing import Any

from tools.heliora_sim.road_test.situations.build import Situation, user
from tools.heliora_sim.road_test.world import KPH


def lies_there(v: float, d: float = 0.0, kind: str = "debris", weather: str = "day", no_brake: bool = False, mild: bool = False) -> dict[str, Any]:
  actors = [user(kind, max(90.0, v * KPH * 7), 0, d, kind=kind, hazard=not no_brake)]
  return {"v_kph": v, "actors": actors, "weather": weather, "duration": 24, "no_brake": no_brake, "mild": mild}


def taper(v: float, weather: str = "day") -> dict[str, Any]:
  """Cones that close our lane from the right, one every 6 m."""
  return {"v_kph": v, "actors": [user(f"cone{i}", 110 + 6 * i, 0, min(0.3 * i - 2.4, 1.5), kind="cone") for i in range(14)], "weather": weather, "duration": 30}


def row(v: float, d: float, no_brake: bool = False) -> dict[str, Any]:
  actors = [user(f"cone{i}", 90 + 12 * i, 0, d, kind="cone", hazard=False) for i in range(12)]
  return {"v_kph": v, "actors": actors, "duration": 24, "no_brake": no_brake, "mild": not no_brake, "must_go": True}


def both_sides(v: float, room: float) -> dict[str, Any]:
  actors = [user(f"cone{side}{i}", 90 + 10 * i, 0, side * room, kind="cone", hazard=False) for i in range(8) for side in (-1, 1)]
  return {"v_kph": v, "actors": actors, "duration": 24, "mild": True, "must_go": True}


def luggage(v: float, gap: float, d: float) -> dict[str, Any]:
  """Luggage on a truck in the next lane, which the detector takes for debris."""
  return {"v_kph": v, "actors": [user("luggage", gap, v, d, kind="debris", hazard=False)], "duration": 16, "no_brake": True}


SITUATIONS = [
  Situation("debris_in_lane", "Something lies in the middle of our lane.", lies_there, {
    "30": {"v": 30}, "40": {"v": 40}, "50": {"v": 50}, "60": {"v": 60}, "80": {"v": 80}, "50_night": {"v": 50, "weather": "night"}}),
  Situation("debris_at_edge", "Something lies at the edge of our lane, with just enough room to pass inside it.", lies_there, {
    "40_right": {"v": 40, "d": -1.55, "mild": True}, "60_right": {"v": 60, "d": -1.6, "mild": True}, "50_left": {"v": 50, "d": 1.55, "mild": True}}),
  Situation("debris_beside_road", "Something lies in the next lane: no reason to brake.", lies_there, {
    "50": {"v": 50, "d": -3.2, "no_brake": True}, "100": {"v": 100, "d": 3.4, "no_brake": True}}),
  Situation("cone_in_lane", "One cone stands in our lane.", lies_there, {
    "40": {"v": 40, "kind": "cone"}, "60": {"v": 60, "kind": "cone"}, "50_edge": {"v": 50, "kind": "cone", "d": -1.2, "mild": True}}),
  Situation("lane_closed", "Cones close our lane step by step.", taper, {
    "40": {"v": 40}, "60": {"v": 60}, "80": {"v": 80}, "50_night": {"v": 50, "weather": "night"}}),
  Situation("cones_along_lane", "A row of cones along our lane, which stays open.", row, {
    "60": {"v": 60, "d": -2.1}, "80": {"v": 80, "d": -2.1}, "100": {"v": 100, "d": 2.3}}),
  Situation("cones_in_next_lane", "Cones further away than the next lane: no reason to brake hard.", row, {
    "60": {"v": 60, "d": -4.5, "no_brake": True}, "100": {"v": 100, "d": -4.5, "no_brake": True}}),
  Situation("between_cones", "Our lane runs between two rows of cones.", both_sides, {
    "40": {"v": 40, "room": 1.8}, "60": {"v": 60, "room": 1.9}}),
  Situation("luggage_on_truck", "Luggage on a truck beside us, which moves along with us.", luggage, {
    "60": {"v": 60, "gap": 15, "d": -2.4}, "100": {"v": 100, "gap": 25, "d": 2.4}, "80_ahead": {"v": 80, "gap": 45, "d": 0.3}}),
]
