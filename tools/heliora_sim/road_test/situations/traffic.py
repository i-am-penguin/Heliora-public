"""The vehicle ahead: waves, trucks, leads that leave the lane, stopping and moving off again."""
from __future__ import annotations

from typing import Any

from tools.heliora_sim.road_test.situations.build import Situation, headway, user
from tools.heliora_sim.road_test.world import KPH, LANE_M, At, Gap, Shift, Speed, Then


def speed_waves(v: float, swing: float, period: float, kind: str = "car") -> dict[str, Any]:
  steps = [(At(2.0), Speed((v - swing) * KPH, 1.2))]
  for i in range(4):
    steps.append((Then(period / 2), Speed((v if i % 2 == 0 else v - swing) * KPH, 1.2)))
  return {"v_kph": v, "actors": [user("lead", headway(v), v, steps=steps, kind=kind)], "duration": 6 + 2.5 * period}


def lead_leaves(v: float, slow: float, side: int) -> dict[str, Any]:
  lead = user("lead", 90, slow, steps=[(Gap(headway(slow, 2.0)), Shift(side * LANE_M, 3.5))])
  return {"v_kph": v, "actors": [lead], "duration": 30, "must_go": True, "mild": True}


def lead_reveals_slower(v: float, slow: float, reveal: float, kind: str = "car") -> dict[str, Any]:
  ahead = user("slow", headway(v) + 5 + reveal + (v - slow) * KPH * 3, slow, kind=kind)
  lead = user("lead", headway(v), v, steps=[(At(3.0), Shift(LANE_M, 2.5))], hazard=False)
  return {"v_kph": v, "actors": [lead, ahead], "duration": 22}


def lead_turns_off(v: float, turn: float) -> dict[str, Any]:
  lead = user("lead", headway(v), v, steps=[(At(2.0), Speed(turn * KPH, 1.8)), (Then((v - turn) * KPH / 1.8), Shift(-4.5, 3.0))])
  return {"v_kph": v, "actors": [lead], "duration": 25, "must_go": True}


def lead_slows_for_bump(v: float, bumps: int) -> dict[str, Any]:
  steps = []
  for i in range(bumps):
    steps += [(At(2.0) if i == 0 else Then(6.0), Speed(15 * KPH, 2.2)), (Then(max(3.0, (v - 15) * KPH / 2.2 + 1.0)), Speed(v * KPH, 1.5))]
  return {"v_kph": v, "actors": [user("lead", headway(v), v, steps=steps)], "duration": 14 + 12 * bumps, "must_go": True}


def truck_on_climb(v: float, end: float, grade: float) -> dict[str, Any]:
  truck = user("truck", 60, v - 5, steps=[(At(1.0), Speed(end * KPH, 0.5))], kind="truck")
  return {"v_kph": v, "actors": [truck], "grade": grade, "duration": 35}


def motorcycle_lead(v: float, brake: float, weather: str = "day") -> dict[str, Any]:
  bike = user("bike", headway(v), v, d=0.7, steps=[(At(3.0), Speed(0.4 * v * KPH, brake))], kind="motorcycle")
  return {"v_kph": v, "actors": [bike], "weather": weather}


def slow_vehicle(v: float, slow: float, kind: str, weather: str = "day") -> dict[str, Any]:
  return {"v_kph": v, "actors": [user("slow", 230, slow, kind=kind)], "weather": weather, "duration": 25}


def creeping_queue(top: float, stop: float, cycles: int = 4) -> dict[str, Any]:
  steps = [(At(1.0), Speed(top * KPH, 0.9))]
  for _ in range(cycles):
    steps += [(Then(5.0), Speed(0.0, 1.0)), (Then(stop), Speed(top * KPH, 0.9))]
  steps.append((Then(5.0), Speed(40 * KPH, 1.0)))
  return {"v_kph": 0.0, "set_kph": 60, "actors": [user("lead", 5, 0, steps=steps)], "duration": 12 + cycles * (5 + stop), "must_go": True}


def moving_off(wait: float, accel: float, gap: float = 5.0) -> dict[str, Any]:
  lead = user("lead", gap, 0, steps=[(At(wait), Speed(70 * KPH, accel))], hazard=False)
  return {"v_kph": 0.0, "set_kph": 80, "actors": [lead], "duration": wait + 16, "must_go": True}


def bus_stops(v: float, wait: float, d: float = 0.0) -> dict[str, Any]:
  steps = [(At(2.0), Speed(0.0, 1.5)), (Then(v * KPH / 1.5 + wait), Speed(v * KPH, 0.9))]
  return {"v_kph": v, "actors": [user("bus", headway(v), v, d=d, steps=steps, kind="bus")], "duration": 22 + v * KPH / 1.5 + wait, "must_go": True}


def brake_check(v: float, brake: float, hold: float, gap_s: float) -> dict[str, Any]:
  steps = [(At(3.0), Speed(0.0, brake)), (Then(hold), Speed(v * KPH, 2.0))]
  return {"v_kph": v, "actors": [user("lead", 4 + v * KPH * gap_s, v, steps=steps)], "duration": 18}


def convoy(v: float, end: float, brake: float, cars: int = 4) -> dict[str, Any]:
  actors, gap = [], headway(v)
  for i in range(cars):  # the car furthest ahead brakes first and the wave travels back
    late = (cars - 1 - i) * 0.9
    actors.append(user(f"car{i}", gap, v, steps=[(At(2.0 + late), Speed(end * KPH, brake + 0.4 * (cars - 1 - i)))]))
    gap += 4.6 + v * KPH * 1.1
  return {"v_kph": v, "actors": actors, "duration": 22}


def tailgated(v: float, end: float, brake: float, behind: float) -> dict[str, Any]:
  lead = user("lead", headway(v), v, steps=[(At(3.0), Speed(end * KPH, brake))])
  tail = user("tail", -behind, v, follows_ego=True, hazard=False)
  return {"v_kph": v, "actors": [lead, tail], "duration": 20}


def close_follow_opens(v: float, start_s: float) -> dict[str, Any]:
  """Somebody has just squeezed in: the gap is short but not closing, so ease off rather than brake."""
  return {"v_kph": v, "actors": [user("lead", v * KPH * start_s, v)], "duration": 25, "no_brake": True}


SITUATIONS = [
  Situation("speed_waves", "The lead keeps slowing and speeding up.", speed_waves, {
    "50_by_15": {"v": 50, "swing": 15, "period": 10}, "80_by_20": {"v": 80, "swing": 20, "period": 14}, "110_by_25": {"v": 110, "swing": 25, "period": 16},
    "truck_80_by_15": {"v": 80, "swing": 15, "period": 18, "kind": "truck"}}),
  Situation("lead_leaves", "A slow lead changes lane and frees the road.", lead_leaves, {
    "60_right": {"v": 60, "slow": 40, "side": -1}, "80_left": {"v": 80, "slow": 55, "side": 1}, "100_right": {"v": 100, "slow": 70, "side": -1},
    "120_right": {"v": 120, "slow": 90, "side": -1}}),
  Situation("lead_reveals_slower", "The lead changes lane and uncovers something slower that it was hiding.", lead_reveals_slower, {
    "60_bicycle_speed": {"v": 60, "slow": 20, "reveal": 25}, "80_van": {"v": 80, "slow": 45, "reveal": 35, "kind": "van"},
    "100_truck": {"v": 100, "slow": 70, "reveal": 30, "kind": "truck"}, "50_stopped": {"v": 50, "slow": 0, "reveal": 35},
    "120_truck": {"v": 120, "slow": 80, "reveal": 45, "kind": "truck"}}),
  Situation("lead_turns_off", "The lead slows down and turns off to the right.", lead_turns_off, {
    "50": {"v": 50, "turn": 18}, "70": {"v": 70, "turn": 20}, "90_slip_road": {"v": 90, "turn": 50}, "100_petrol_station": {"v": 100, "turn": 40}}),
  Situation("lead_slows_for_bump", "The lead slows to walking pace for speed bumps and drives on.", lead_slows_for_bump, {
    "40_one": {"v": 40, "bumps": 1}, "50_one": {"v": 50, "bumps": 1}, "60_one": {"v": 60, "bumps": 1}, "40_three": {"v": 40, "bumps": 3}}),
  Situation("truck_on_climb", "A loaded truck loses speed on a hill.", truck_on_climb, {
    "80_to_40": {"v": 80, "end": 40, "grade": 0.06}, "100_to_50": {"v": 100, "end": 50, "grade": 0.05}, "60_to_25": {"v": 60, "end": 25, "grade": 0.08}}),
  Situation("motorcycle_lead", "A motorcycle near the lane line brakes.", motorcycle_lead, {
    "50": {"v": 50, "brake": 2.0}, "80": {"v": 80, "brake": 2.5}, "110": {"v": 110, "brake": 2.0}, "60_night": {"v": 60, "brake": 2.5, "weather": "night"}}),
  Situation("slow_vehicle", "Catching up with something very slow on a fast road.", slow_vehicle, {
    "80_forklift": {"v": 80, "slow": 20, "kind": "van"}, "100_tractor": {"v": 100, "slow": 30, "kind": "truck"},
    "110_recovery_truck": {"v": 110, "slow": 50, "kind": "truck"},
    "80_night_van": {"v": 80, "slow": 30, "kind": "van", "weather": "night"}, "60_street_sweeper": {"v": 60, "slow": 8, "kind": "truck"}}),
  Situation("creeping_queue", "Stop and go at walking pace, then the queue clears.", creeping_queue, {
    "8_short_stops": {"top": 8, "stop": 5}, "15_short_stops": {"top": 15, "stop": 6}, "12_long_stops": {"top": 12, "stop": 12, "cycles": 2},
    "25_short_stops": {"top": 25, "stop": 10, "cycles": 3}}),
  Situation("moving_off", "Standing behind a lead that drives away.", moving_off, {
    "gentle": {"wait": 3, "accel": 0.8}, "brisk": {"wait": 3, "accel": 2.0}, "after_30_s": {"wait": 30, "accel": 1.3},
    "gap_2_m": {"wait": 4, "accel": 1.3, "gap": 2.5}}),
  Situation("bus_stops", "A bus ahead stops in the lane and moves off again.", bus_stops, {
    "40": {"v": 40, "wait": 8}, "50": {"v": 50, "wait": 12}, "60_half_in_bay": {"v": 60, "wait": 8, "d": -1.2}}),
  Situation("brake_check", "The lead brakes hard for a moment for no reason.", brake_check, {
    "60": {"v": 60, "brake": 4.0, "hold": 3.0, "gap_s": 1.4}, "80": {"v": 80, "brake": 5.0, "hold": 2.8, "gap_s": 1.4},
    "110": {"v": 110, "brake": 5.0, "hold": 3.2, "gap_s": 1.4}, "100_close": {"v": 100, "brake": 4.0, "hold": 3.0, "gap_s": 1.0}}),
  Situation("convoy", "Braking travels back through four cars and gets harder on the way.", convoy, {
    "60_to_20": {"v": 60, "end": 20, "brake": 1.5}, "80_to_30": {"v": 80, "end": 30, "brake": 1.5}, "100_to_50": {"v": 100, "end": 50, "brake": 1.8},
    "60_to_0": {"v": 60, "end": 0, "brake": 1.6}}),
  Situation("tailgated", "The lead slows down while somebody follows too closely.", tailgated, {
    "80_to_50": {"v": 80, "end": 50, "brake": 1.5, "behind": 12}, "100_to_60": {"v": 100, "end": 60, "brake": 2.0, "behind": 14},
    "120_to_80": {"v": 120, "end": 80, "brake": 2.0, "behind": 15}, "50_to_0": {"v": 50, "end": 0, "brake": 2.0, "behind": 8}}),
  Situation("close_follow_opens", "The gap to the lead is too short but steady, so it only has to ease off.", close_follow_opens, {
    "60": {"v": 60, "start_s": 0.9}, "90": {"v": 90, "start_s": 0.9}, "120": {"v": 120, "start_s": 1.0}}),
]
