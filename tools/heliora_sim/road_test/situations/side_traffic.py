"""Vehicles beside us that come too close. A careful driver moves over a little inside the lane."""
from __future__ import annotations

from typing import Any

from tools.heliora_sim.physics import make_curve_road
from tools.heliora_sim.road_test.situations.build import Situation, user
from tools.heliora_sim.road_test.world import KPH, LANE_M, At, Shift, Speed, Then

# centre to centre, so that the body of the other vehicle is this far over the line into our lane
ON_LINE = {"car": LANE_M / 2 + 0.95, "truck": LANE_M / 2 + 1.25, "bus": LANE_M / 2 + 1.25}


def drifts_close(v: float, side: int, over: float, kind: str = "car", hold: float = 5.0) -> dict[str, Any]:
  other = user("drifter", -3, v, side * LANE_M, [(At(3.0), Shift(side * (ON_LINE[kind] - over), 3.0)), (Then(3.0 + hold), Shift(side * LANE_M, 3.0))], kind,
               hazard=False)
  other.s = 0.0
  return {"v_kph": v, "actors": [other], "duration": 20, "no_brake": True}


def truck_passes(v: float, other: float, side: int = 1, d: float = 3.4) -> dict[str, Any]:
  slower = v > other
  return {"v_kph": v, "actors": [user("truck", 60 if slower else -30, other, side * d, kind="truck", hazard=False)], "duration": 22, "no_brake": True}


def both_sides(v: float, right: float) -> dict[str, Any]:
  left = user("left", 0, v, 3.35, kind="truck", hazard=False)
  other = user("right", 0, v, -right, hazard=False)
  left.s, other.s = 2.0, -1.0
  return {"v_kph": v, "actors": [left, other], "duration": 14, "no_brake": True}


def drifts_in_curve(v: float, radius: float, direction: int) -> dict[str, Any]:
  scene = drifts_close(v, 1, 0.2)
  return scene | {"road": make_curve_road(radius, 60, 60, 500, direction)}


def truck_side_wind(v: float, wind: float) -> dict[str, Any]:
  return truck_passes(v, v - 25) | {"wind": wind}


def drifts_then_moves_in(v: float, slower: float) -> dict[str, Any]:
  other = user("drifter", 16, v - slower, LANE_M, [(At(2.0), Shift(2.4, 2.5)), (Then(4.5), Shift(0, 2.5)), (Then(1.0), Speed((v - slower - 8) * KPH, 1.0))])
  return {"v_kph": v, "actors": [other], "duration": 18}


def narrow_lanes(v: float, d: float) -> dict[str, Any]:
  """Shifted lanes at roadworks: a row of trucks close beside us."""
  trucks = [user(f"truck{i}", 40 + 40 * i, v - 20, d, kind="truck", hazard=False) for i in range(3)]
  return {"v_kph": v, "actors": trucks, "duration": 26, "no_brake": True}


SITUATIONS = [
  Situation("neighbour_drifts_close", "A vehicle next to us drifts over the line and goes back.", drifts_close, {
    "60_left": {"v": 60, "side": 1, "over": 0.2}, "100_left": {"v": 100, "side": 1, "over": 0.2}, "120_right": {"v": 120, "side": -1, "over": 0.3},
    "90_truck": {"v": 90, "side": 1, "over": 0.15, "kind": "truck"}, "80_bus_long": {"v": 80, "side": -1, "over": 0.15, "kind": "bus", "hold": 8}}),
  Situation("passing_a_truck", "We pass a truck, or a truck passes us, with little space.", truck_passes, {
    "100_pass_it": {"v": 100, "other": 80}, "120_pass_it": {"v": 120, "other": 85, "side": -1}, "80_it_passes": {"v": 80, "other": 98}}),
  Situation("boxed_in", "A truck on one side and a car on the other: stay in the middle.", both_sides, {
    "80": {"v": 80, "right": 3.4}, "110": {"v": 110, "right": 3.3}}),
  Situation("neighbour_drifts_in_curve", "The car next to us cuts the curve.", drifts_in_curve, {
    "90_left": {"v": 90, "radius": 450, "direction": 1}, "90_right": {"v": 90, "radius": 450, "direction": -1},
    "70_tight": {"v": 70, "radius": 260, "direction": 1}}),
  Situation("truck_in_side_wind", "Passing a truck in a strong side wind.", truck_side_wind, {
    "100": {"v": 100, "wind": 0.6}, "120": {"v": 120, "wind": 0.6}, "100_other_side": {"v": 100, "wind": -0.6}}),
  Situation("drifts_then_moves_in", "A car hangs on the line, then moves in without a signal.", drifts_then_moves_in, {
    "80": {"v": 80, "slower": 3}, "100": {"v": 100, "slower": 4}, "120": {"v": 120, "slower": 5}}),
  Situation("roadworks_narrow_lanes", "A row of trucks right beside us at roadworks.", narrow_lanes, {
    "80": {"v": 80, "d": 3.0}, "60": {"v": 60, "d": 2.9}, "80_right": {"v": 80, "d": -3.0}}),
]
