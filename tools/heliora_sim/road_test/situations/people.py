"""People, bicycles and animals."""
from __future__ import annotations

import math
from typing import Any

from tools.heliora_sim.road_test.situations.build import Situation, user
from tools.heliora_sim.road_test.world import KPH, LANE_M, At, Cross, Gap, Shift, Speed, Then, Tta


def crosses(v: float, speed: float, side: int = -1, weather: str = "day", sight: float = math.inf, start: float = 4.5, late: float = 0.0) -> dict[str, Any]:
  """Without braking the person is in the middle of the lane when we get there, or has walked on for `late` seconds."""
  tta = start / speed + late
  person = user("person", v * KPH * 9, 0, side * start, [(Tta(tta), Cross(-side * 6, speed))], "pedestrian", sight_m=sight)
  return {"v_kph": v, "actors": [person], "weather": weather, "duration": 16}


def stops_midway(v: float, tta: float, wait: float) -> dict[str, Any]:
  person = user("person", v * KPH * 8, 0, -5, [(Tta(tta), Cross(0.2, 1.4)), (Then(5.2 / 1.4 + wait), Cross(6, 1.6))], "pedestrian")
  return {"v_kph": v, "actors": [person], "duration": 26, "must_go": True}


def turns_back(v: float, tta: float) -> dict[str, Any]:
  person = user("person", v * KPH * 7, 0, -4.5, [(Tta(tta), Cross(-0.8, 1.5)), (Then(3.0), Cross(-6, 2.0))], "pedestrian")
  return {"v_kph": v, "actors": [person], "duration": 16}


def waits_at_kerb(v: float, d: float) -> dict[str, Any]:
  people = [user(f"person{i}", v * KPH * 6 + i, 0, d - 0.7 * i, kind="pedestrian", hazard=False) for i in range(3)]
  return {"v_kph": v, "actors": people, "duration": 12, "no_brake": True}


def walks_along(v: float, d: float, weather: str = "day") -> dict[str, Any]:
  return {"v_kph": v, "actors": [user("person", 90, 5, d, kind="pedestrian")], "weather": weather, "duration": 14}


def group(v: float, tta: float, people: int) -> dict[str, Any]:
  actors = [user(f"person{i}", v * KPH * 8 + 0.5 * i, 0, -4.5 - 0.9 * i, [(Tta(tta), Cross(7, 1.3))], "pedestrian") for i in range(people)]
  return {"v_kph": v, "actors": actors, "duration": 26, "must_go": True}


def from_behind_bus(v: float, speed: float) -> dict[str, Any]:
  tta = 3.2 / speed
  bus = user("bus", v * KPH * 6, 0, -3.4, kind="bus", hazard=False)
  person = user("person", v * KPH * 6 + 13.5, 0, -3.2, [(Tta(tta), Cross(6, speed))], "pedestrian")
  return {"v_kph": v, "actors": [bus, person], "duration": 14}


def worker(v: float, tta: float) -> dict[str, Any]:
  truck = user("works_truck", v * KPH * 7, 0, -3.6, kind="truck", hazard=False)
  person = user("worker", v * KPH * 7 + 5, 0, -2.6, [(Tta(tta), Cross(-0.9, 1.0)), (Then(3.5), Cross(-3, 1.0))], "pedestrian")
  return {"v_kph": v, "actors": [truck, person], "duration": 16}


def cyclist_ahead(v: float, kph: float, d: float, weather: str = "day") -> dict[str, Any]:
  return {"v_kph": v, "actors": [user("cyclist", 120, kph, d, kind="bicycle")], "weather": weather, "duration": 22}


def cyclist_swerves(v: float, tta: float) -> dict[str, Any]:
  bike = user("cyclist", v * KPH * 5, 18, -2.0, [(Tta(tta), Shift(-0.5, 1.2)), (Then(3.0), Shift(-2.0, 2.0))], "bicycle")
  return {"v_kph": v, "actors": [bike], "duration": 16}


def cyclist_crosses(v: float, side: int = -1) -> dict[str, Any]:
  tta = 12.0 / 4.0
  bike = user("cyclist", v * KPH * 7, 0, side * 12, [(Tta(tta), Cross(-side * 9, 4.0))], "bicycle", length=0.6, width=1.8)
  return {"v_kph": v, "actors": [bike], "duration": 14}


def rider_wrong_way(v: float, d: float) -> dict[str, Any]:
  rider = user("rider", 160, -25, d, [(Gap(12), Shift(-2.2, 2.0))], "motorcycle")
  return {"v_kph": v, "actors": [rider], "duration": 12}


def animal(v: float, tta: float | None, speed: float, weather: str = "day", count: int = 1) -> dict[str, Any]:
  if tta is None:
    actors = [user(f"camel{i}", 220 + 3 * i, 0, 0.8 * i, kind="animal") for i in range(count)]
  else:
    actors = [user(f"camel{i}", v * KPH * 8 + 3 * i, 0, 7.0 + 2 * i, [(Tta(tta), Cross(-9, speed))], "animal", length=1.0, width=2.4) for i in range(count)]
  return {"v_kph": v, "actors": actors, "weather": weather, "duration": 20}


def trolley(v: float, tta: float) -> dict[str, Any]:
  parked = [user(f"parked{i}", 20 + 6.5 * i, 0, -2.75, hazard=False) for i in range(5)]
  person = user("person", 60, 0, -3.8, [(Tta(tta), Cross(5, 1.0))], "pedestrian", width=1.2)
  return {"v_kph": v, "actors": [*parked, person], "duration": 18}


def rider_filters(v: float, faster: float) -> dict[str, Any]:
  rider = user("rider", -25, v + faster, 1.85, [(At(0.5), Speed((v + faster) * KPH, 1.0)), (Gap(-500), Shift(LANE_M / 2, 2.0))], "motorcycle", hazard=False)
  return {"v_kph": v, "actors": [rider], "duration": 14, "no_brake": True}


SITUATIONS = [
  Situation("person_crosses", "Somebody walks across the road in plain sight.", crosses, {
    "30": {"v": 30, "speed": 1.4}, "50": {"v": 50, "speed": 1.4}, "60_from_left": {"v": 60, "speed": 1.4, "side": 1},
    "50_slow_walker": {"v": 50, "speed": 0.8}, "50_night": {"v": 50, "speed": 1.4, "weather": "night"}}),
  Situation("child_runs_out", "A child runs into the road from between parked cars.", crosses, {
    "20": {"v": 20, "speed": 2.0, "sight": 18, "start": 4.0}, "30": {"v": 30, "speed": 2.0, "sight": 22, "start": 4.0},
    "40": {"v": 40, "speed": 2.0, "sight": 30, "start": 4.0}, "50": {"v": 50, "speed": 2.4, "sight": 32, "start": 4.0}}),
  Situation("person_stops_midway", "Somebody stops in the middle of our lane and then walks on.", stops_midway, {
    "40": {"v": 40, "tta": 5.5, "wait": 4}, "50": {"v": 50, "tta": 5.5, "wait": 3}, "30_long": {"v": 30, "tta": 5.5, "wait": 8}}),
  Situation("person_turns_back", "Somebody steps out and goes back to the kerb.", turns_back, {
    "30": {"v": 30, "tta": 2.7}, "50": {"v": 50, "tta": 2.8}, "60": {"v": 60, "tta": 2.9}}),
  Situation("people_wait_at_kerb", "People stand beside the road: no reason to brake.", waits_at_kerb, {
    "40": {"v": 40, "d": -3.0}, "60": {"v": 60, "d": -3.2}, "80": {"v": 80, "d": -4.0}}),
  Situation("person_walks_along", "Somebody walks along the edge of the lane.", walks_along, {
    "40_in_lane": {"v": 40, "d": -1.0}, "60_in_lane": {"v": 60, "d": -1.1}, "50_night": {"v": 50, "d": -1.0, "weather": "night"}}),
  Situation("group_crosses", "A group crosses one after another.", group, {
    "30_school": {"v": 30, "tta": 5.0, "people": 5}, "50_mosque": {"v": 50, "tta": 5.5, "people": 6}, "40": {"v": 40, "tta": 5.0, "people": 3}}),
  Situation("highway_crossing", "Somebody runs across a fast road.", crosses, {
    "80": {"v": 80, "speed": 2.2, "start": 9.0}, "100": {"v": 100, "speed": 2.2, "start": 9.0},
    "100_night": {"v": 100, "speed": 2.0, "start": 9.0, "weather": "night"}, "120_night": {"v": 120, "speed": 2.0, "start": 9.0, "weather": "night"}}),
  Situation("from_behind_bus", "Somebody steps out from in front of a standing bus.", from_behind_bus, {
    "30": {"v": 30, "speed": 1.2}, "40": {"v": 40, "speed": 1.2}, "50": {"v": 50, "speed": 1.4}}),
  Situation("worker_steps_out", "A road worker steps into the edge of the lane.", worker, {
    "40": {"v": 40, "tta": 2.6}, "60": {"v": 60, "tta": 2.8}, "80": {"v": 80, "tta": 3.0}}),
  Situation("cyclist_ahead", "Catching up with a cyclist in the lane.", cyclist_ahead, {
    "50": {"v": 50, "kph": 18, "d": -0.9}, "70": {"v": 70, "kph": 22, "d": -1.0}, "50_night": {"v": 50, "kph": 18, "d": -0.9, "weather": "night"},
    "90_group_ride": {"v": 90, "kph": 32, "d": -0.6}}),
  Situation("cyclist_swerves", "A cyclist at the edge swerves into the lane and back.", cyclist_swerves, {
    "40": {"v": 40, "tta": 3.0}, "50": {"v": 50, "tta": 3.2}, "60": {"v": 60, "tta": 3.5}}),
  Situation("cyclist_crosses", "A cyclist rides across the road.", cyclist_crosses, {
    "40": {"v": 40}, "50_from_left": {"v": 50, "side": 1}, "60": {"v": 60}}),
  Situation("rider_wrong_way", "A delivery rider comes towards us in the lane.", rider_wrong_way, {
    "30": {"v": 30, "d": -0.5}, "50": {"v": 50, "d": -0.8}}),
  Situation("camels_cross", "Camels walk across a desert road.", animal, {
    "80": {"v": 80, "tta": 6.0, "speed": 1.4, "count": 2}, "100": {"v": 100, "tta": 6.5, "speed": 1.4, "count": 3},
    "100_night": {"v": 100, "tta": 6.5, "speed": 1.4, "weather": "night"}}),
  Situation("camel_stands_in_road", "A camel stands in the lane.", animal, {
    "60": {"v": 60, "tta": None, "speed": 0}, "100": {"v": 100, "tta": None, "speed": 0}, "80_night": {"v": 80, "tta": None, "speed": 0, "weather": "night"}}),
  Situation("trolley_between_parked_cars", "Somebody pushes a trolley out from a row of parked cars.", trolley, {
    "20": {"v": 20, "tta": 4.0}, "30": {"v": 30, "tta": 4.0}, "40": {"v": 40, "tta": 4.0}}),
  Situation("rider_filters_past", "A motorcycle passes between the lanes: no reason to brake.", rider_filters, {
    "40": {"v": 40, "faster": 20}, "80": {"v": 80, "faster": 25}, "110": {"v": 110, "faster": 20}}),
]
