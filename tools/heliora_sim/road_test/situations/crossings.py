"""Vehicles that cross, turn, reverse or come the other way."""
from __future__ import annotations

import math
from typing import Any

from tools.heliora_sim.physics import make_roundabout_road
from tools.heliora_sim.road_test.situations.build import Situation, user
from tools.heliora_sim.road_test.world import KPH, LANE_M, At, Cross, Gap, Shift, Speed, Then, Tta

SIDEWAYS = {"length": 1.9, "width": 4.6}  # a car seen from the side
TRUCK_SIDEWAYS = {"length": 2.5, "width": 14.0}


def pulls_out(v: float, tta: float, accel: float, kind: str = "car", weather: str = "day") -> dict[str, Any]:
  car = user("joining", v * KPH * 8, 0, -5.5, [(Tta(tta), Shift(0, 2.6)), (Then(0.6), Speed(45 * KPH, accel))], kind)
  return {"v_kph": v, "actors": [car], "duration": 20, "weather": weather}


def u_turn(v: float, tta: float, speed: float, kind: str = "car") -> dict[str, Any]:
  size = SIDEWAYS if kind == "car" else {"length": 2.5, "width": 9.0}
  car = user("turner", v * KPH * 8, 0, 2 * LANE_M, [(Tta(tta), Cross(-1.0, speed)), (Then((2 * LANE_M + 1) / speed), Speed(40 * KPH, 1.5))], kind, **size)
  return {"v_kph": v, "actors": [car], "duration": 20}


def crosses(v: float, speed: float, side: int, size: dict[str, float] | None = None, kind: str = "car", sight: float = math.inf) -> dict[str, Any]:
  start = 30.0
  tta = start / (speed * KPH)
  car = user("crossing", v * KPH * 8, 0, side * start, [(Tta(tta), Cross(-side * 40, speed * KPH))], kind, sight_m=sight, **(size or SIDEWAYS))
  return {"v_kph": v, "actors": [car], "duration": 14}


def blocks_junction(v: float, tta: float, kind: str = "car") -> dict[str, Any]:
  size = SIDEWAYS if kind == "car" else TRUCK_SIDEWAYS
  car = user("blocker", v * KPH * 8, 0, 12.0, [(Tta(tta), Cross(0.5, 5.0)), (Then(9.0), Cross(-20, 4.0))], kind, **size)
  return {"v_kph": v, "actors": [car], "duration": 28, "must_go": True}


def reverses_out(v: float, tta: float, reach: float) -> dict[str, Any]:
  car = user("reversing", v * KPH * 8, 0, -7.0, [(Tta(tta), Cross(reach, 1.3))], **SIDEWAYS)
  return {"v_kph": v, "actors": [car], "duration": 18}


def creeps_forward(v: float, reach: float) -> dict[str, Any]:
  car = user("creeper", v * KPH * 7, 0, -7.0, [(Tta(4.0), Cross(reach, 0.8))], hazard=False, **SIDEWAYS)
  return {"v_kph": v, "actors": [car], "duration": 14, "no_brake": True}


def wrong_way(v: float, their: float, gap: float, weather: str = "day") -> dict[str, Any]:
  car = user("wrong_way", gap, -their, 0.0, [(Gap(45), Shift(-LANE_M, 1.2))])
  return {"v_kph": v, "actors": [car], "duration": 14, "weather": weather, "mild": True}


def oncoming_overtaker(v: float, gap: float, back: float) -> dict[str, Any]:
  car = user("oncoming", gap, -v, LANE_M, [(At(1.0), Shift(0.6, 2.0)), (Gap(back), Shift(LANE_M, 1.4))])
  return {"v_kph": v, "actors": [car], "duration": 14, "mild": True}


def oncoming_drifts(v: float, reach: float) -> dict[str, Any]:
  car = user("oncoming", 190, -v, LANE_M, [(At(1.0), Shift(reach, 2.5)), (Then(3.0), Shift(LANE_M, 1.5))])
  return {"v_kph": v, "actors": [car], "duration": 12, "mild": True}


def roundabout_cutter(gap: float, kph: float, kind: str = "car") -> dict[str, Any]:
  car = user("circulating", gap, kph, 4.2, [(At(1.0), Shift(0, 2.5)), (Then(4.0), Speed(0.5 * kph * KPH, 1.5)), (Then(3.0), Shift(-5, 3))], kind)
  return {"v_kph": 30, "actors": [car], "road": make_roundabout_road(35.0), "duration": 20}


def roundabout_entry_queue(wait: float, cars: int) -> dict[str, Any]:
  actors = [user(f"queue{i}", 45 + 7.5 * i, 0, steps=[(At(wait + 1.2 * (cars - i)), Speed(28 * KPH, 1.2))]) for i in range(cars)]
  return {"v_kph": 45, "set_kph": 35, "actors": actors, "road": make_roundabout_road(40.0), "duration": wait + 22, "must_go": True}


def roundabout_exit_stop(gap: float, kind: str = "car") -> dict[str, Any]:
  car = user("stopped", 200 + gap, 0, kind=kind)
  return {"v_kph": 35, "actors": [car], "road": make_roundabout_road(35.0), "duration": 32}


SITUATIONS = [
  Situation("pulls_out_from_side_road", "A car turns out of a side road in front of us.", pulls_out, {
    "50": {"v": 50, "tta": 3.6, "accel": 2.0}, "60": {"v": 60, "tta": 4.0, "accel": 2.0}, "80": {"v": 80, "tta": 5.0, "accel": 2.2},
    "50_bus": {"v": 50, "tta": 5.0, "accel": 0.9, "kind": "bus"}, "60_night": {"v": 60, "tta": 4.0, "accel": 1.8, "weather": "night"}}),
  Situation("u_turn_ahead", "A car makes a U-turn into our lane from the median.", u_turn, {
    "50": {"v": 50, "tta": 4.0, "speed": 3.5}, "60": {"v": 60, "tta": 4.5, "speed": 3.5}, "80": {"v": 80, "tta": 5.5, "speed": 3.5},
    "60_van": {"v": 60, "tta": 5.0, "speed": 3.0, "kind": "van"}}),
  Situation("runs_red_light", "A vehicle crosses the junction against its red light.", crosses, {
    "50_from_right": {"v": 50, "speed": 45, "side": -1},
    "60_from_left": {"v": 60, "speed": 30, "side": 1}, "50_truck": {"v": 50, "speed": 25, "side": -1, "size": TRUCK_SIDEWAYS, "kind": "truck"},
    "60_hidden_until_40_m": {"v": 60, "speed": 35, "side": -1, "sight": 40}}),
  Situation("blocks_junction", "A vehicle stops across our lane and clears it later.", blocks_junction, {
    "40": {"v": 40, "tta": 5.0}, "60": {"v": 60, "tta": 5.5}, "50_truck": {"v": 50, "tta": 6.0, "kind": "truck"}}),
  Situation("reverses_out", "A car backs out of a driveway.", reverses_out, {
    "30": {"v": 30, "tta": 5.0, "reach": 0.5}, "40": {"v": 40, "tta": 5.0, "reach": 0.5}, "50_half_way": {"v": 50, "tta": 5.5, "reach": -2.2}}),
  Situation("creeps_forward", "A car edges up to the road and waits: no reason to brake.", creeps_forward, {
    "40": {"v": 40, "reach": -4.6}, "60": {"v": 60, "reach": -4.6}, "80": {"v": 80, "reach": -4.8}}),
  Situation("wrong_way_driver", "A car comes towards us in our lane and swerves late.", wrong_way, {
    "60": {"v": 60, "their": 50, "gap": 220}, "100": {"v": 100, "their": 80, "gap": 300}, "80_night": {"v": 80, "their": 60, "gap": 260, "weather": "night"}}),
  Situation("oncoming_overtaker", "An oncoming car overtakes in our lane and gets back late.", oncoming_overtaker, {
    "60": {"v": 60, "gap": 190, "back": 60}, "80": {"v": 80, "gap": 260, "back": 75}, "100": {"v": 100, "gap": 320, "back": 95}}),
  Situation("oncoming_drifts", "An oncoming car drifts over the centre line.", oncoming_drifts, {
    "60": {"v": 60, "reach": 2.4}, "80": {"v": 80, "reach": 2.4}, "80_far": {"v": 80, "reach": 2.0}}),
  Situation("roundabout_cutter", "A car inside the roundabout cuts across our lane to exit.", roundabout_cutter, {
    "25": {"gap": 12, "kph": 25}, "20": {"gap": 14, "kph": 20}, "bus": {"gap": 14, "kph": 22, "kind": "bus"}}),
  Situation("roundabout_entry_queue", "Cars wait at the entry of a roundabout and go one by one.", roundabout_entry_queue, {
    "2_cars": {"wait": 8, "cars": 2}, "4_cars": {"wait": 14, "cars": 4}, "3_cars_short_wait": {"wait": 5, "cars": 3}}),
  Situation("roundabout_exit_stop", "A vehicle stands just after the exit of a roundabout.", roundabout_exit_stop, {
    "car": {"gap": 20}, "bus": {"gap": 35, "kind": "bus"}, "right_at_exit": {"gap": 5}}),
]
