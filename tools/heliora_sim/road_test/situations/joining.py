"""Vehicles that come into the lane from the side."""
from __future__ import annotations

from typing import Any

from tools.heliora_sim.road_test.situations.build import Situation, user
from tools.heliora_sim.road_test.world import KPH, LANE_M, At, Gap, Shift, Speed, Then


def faster_car(v: float, gap: float, faster: float, side: int = 1, kind: str = "car") -> dict[str, Any]:
  car = user("cutter", gap, v + faster, side * LANE_M, [(At(2.0), Shift(0, 2.5))], kind, hazard=False)
  return {"v_kph": v, "actors": [car], "no_brake": True, "duration": 15}


def then_brakes(v: float, gap: float, end: float, brake: float) -> dict[str, Any]:
  car = user("cutter", gap, v, LANE_M, [(At(2.0), Shift(0, 2.5)), (Then(2.5), Speed(end * KPH, brake))])
  return {"v_kph": v, "actors": [car], "duration": 18}


def from_both_sides(v: float, gap: float, slower: float) -> dict[str, Any]:
  left = user("left", gap, v - slower, LANE_M, [(At(2.0), Shift(0, 3))])
  right = user("right", gap + 25, v - slower - 5, -LANE_M, [(At(3.0), Shift(0, 3))])
  return {"v_kph": v, "actors": [left, right], "duration": 20}


def across_two_lanes(v: float, gap: float, slower: float, duration: float) -> dict[str, Any]:
  return {"v_kph": v, "actors": [user("cutter", gap, v - slower, 2 * LANE_M, [(At(1.5), Shift(0, duration))])], "duration": 18}


def through_to_exit(v: float, gap: float, slower: float) -> dict[str, Any]:
  car = user("cutter", gap, v - slower, LANE_M, [(At(2.0), Shift(-LANE_M, 4.5))])
  return {"v_kph": v, "actors": [car], "duration": 18, "mild": True}


def aborted(v: float, gap: float, reach: float, slower: float = 5) -> dict[str, Any]:
  car = user("cutter", gap, v - slower, LANE_M, [(At(2.0), Shift(reach, 1.8)), (Then(2.2), Shift(LANE_M, 2.0))])
  return {"v_kph": v, "actors": [car], "duration": 14, "mild": True}


def long_vehicle(v: float, gap: float, slower: float, kind: str, duration: float = 5.0) -> dict[str, Any]:
  return {"v_kph": v, "actors": [user("long", gap, v - slower, -LANE_M, [(At(2.0), Shift(0, duration))], kind)], "duration": 22}


def motorcycle(v: float, gap: float, faster: float, weather: str = "day") -> dict[str, Any]:
  bike = user("bike", gap, v + faster, 1.9, [(At(1.5), Shift(0.3, 1.2)), (Then(1.5), Speed((v - 15) * KPH, 2.5))], "motorcycle")
  return {"v_kph": v, "actors": [bike], "weather": weather, "duration": 16}


def queue_jumper(v: float, gap: float, lead_gap: float) -> dict[str, Any]:
  lead = user("lead", lead_gap, v, hazard=False)
  jumper = user("jumper", gap, v - 3, -LANE_M, [(At(2.0), Shift(0, 3)), (Then(3.0), Speed(0.5 * v * KPH, 1.5))])
  return {"v_kph": v, "actors": [jumper, lead], "duration": 16}


def on_ramp(v: float, start: float, end: float, gap: float, kind: str = "car") -> dict[str, Any]:
  car = user("joining", gap, start, -LANE_M, [(At(0.0), Speed(end * KPH, 1.3 if kind == "car" else 0.5)), (Gap(gap * 0.55), Shift(0, 3.5))], kind)
  return {"v_kph": v, "actors": [car], "duration": 24}


def side_by_side(v: float, gap: float) -> dict[str, Any]:
  """The slip road ends and the car next to us has to get in: there is only room if we let it."""
  car = user("joining", gap, v, -LANE_M, [(At(2.0), Shift(-2.4, 2.0)), (Then(2.0), Shift(0, 3.0))])
  return {"v_kph": v, "actors": [car], "duration": 16, "mild": True}


def lane_ends(v: float, gap: float) -> dict[str, Any]:
  cars = [user(f"zip{i}", gap + i * 32, v - 12, LANE_M, [(At(2.0 + 0.5 * i), Shift(0, 3.5)), (Then(4.0), Speed((v - 25) * KPH, 1.0))]) for i in range(3)]
  return {"v_kph": v, "actors": cars, "duration": 22}


def straddles_line(v: float, slower: float, d: float, kind: str = "car") -> dict[str, Any]:
  return {"v_kph": v, "actors": [user("straddler", 110, v - slower, d, kind=kind)], "duration": 25}


def with_tail(v: float, gap: float, slower: float, behind: float) -> dict[str, Any]:
  cutter = user("cutter", gap, v - slower, LANE_M, [(At(3.0), Shift(0, 2.5))])
  tail = user("tail", -behind, v, follows_ego=True, hazard=False)
  return {"v_kph": v, "actors": [cutter, tail], "duration": 18}


def leaves_layby(v: float, gap: float, accel: float, kind: str = "car") -> dict[str, Any]:
  car = user("joining", 180, 0, -3.2, [(Gap(gap), Speed(50 * KPH, accel)), (Then(0.5), Shift(0, 3.5))], kind)
  return {"v_kph": v, "actors": [car], "duration": 26}


SITUATIONS = [
  Situation("faster_car_cuts_in", "A faster car moves in close ahead and pulls away: no reason to brake hard.", faster_car, {
    "60": {"v": 60, "gap": 9, "faster": 12}, "90": {"v": 90, "gap": 12, "faster": 15}, "120": {"v": 120, "gap": 15, "faster": 20},
    "100_van_right": {"v": 100, "gap": 13, "faster": 10, "side": -1, "kind": "van"}}),
  Situation("cuts_in_then_brakes", "A car moves in ahead and brakes straight away.", then_brakes, {
    "50": {"v": 50, "gap": 14, "end": 15, "brake": 2.5}, "70": {"v": 70, "gap": 20, "end": 30, "brake": 2.5},
    "90": {"v": 90, "gap": 26, "end": 45, "brake": 2.5},
    "110": {"v": 110, "gap": 32, "end": 60, "brake": 3.0}, "80_hard": {"v": 80, "gap": 28, "end": 0, "brake": 4.0}}),
  Situation("cut_in_from_both_sides", "One car moves in from the left and another from the right.", from_both_sides, {
    "70": {"v": 70, "gap": 28, "slower": 10}, "100": {"v": 100, "gap": 38, "slower": 12}, "120": {"v": 120, "gap": 45, "slower": 15}}),
  Situation("across_two_lanes", "A car sweeps over two lanes in one go.", across_two_lanes, {
    "80": {"v": 80, "gap": 40, "slower": 15, "duration": 4}, "100": {"v": 100, "gap": 45, "slower": 15, "duration": 4},
    "120": {"v": 120, "gap": 60, "slower": 25, "duration": 4}, "100_quick": {"v": 100, "gap": 45, "slower": 20, "duration": 2.8}}),
  Situation("through_to_exit", "A car crosses our lane to reach its exit.", through_to_exit, {
    "80": {"v": 80, "gap": 22, "slower": 8}, "100": {"v": 100, "gap": 28, "slower": 12}, "120": {"v": 120, "gap": 38, "slower": 20}}),
  Situation("aborted_cut_in", "A car starts to move over and goes back.", aborted, {
    "60": {"v": 60, "gap": 14, "reach": 2.2}, "100": {"v": 100, "gap": 22, "reach": 2.2}, "120": {"v": 120, "gap": 28, "reach": 1.6}}),
  Situation("long_vehicle_cuts_in", "A truck or bus takes its time to move over.", long_vehicle, {
    "60_bus": {"v": 60, "gap": 22, "slower": 12, "kind": "bus"}, "90_truck": {"v": 90, "gap": 35, "slower": 15, "kind": "truck"},
    "120_truck": {"v": 120, "gap": 65, "slower": 35, "kind": "truck"},
    "80_truck_slow_move": {"v": 80, "gap": 30, "slower": 8, "kind": "truck", "duration": 8}}),
  Situation("motorcycle_filters_in", "A motorcycle slips in ahead and slows down.", motorcycle, {
    "50": {"v": 50, "gap": 6, "faster": 12}, "80": {"v": 80, "gap": 8, "faster": 15}, "110": {"v": 110, "gap": 12, "faster": 20},
    "60_night": {"v": 60, "gap": 8, "faster": 12, "weather": "night"}}),
  Situation("queue_jumper", "A car squeezes into the gap in slow traffic and brakes.", queue_jumper, {
    "20": {"v": 20, "gap": 4, "lead_gap": 16}, "30": {"v": 30, "gap": 5, "lead_gap": 20}, "40": {"v": 40, "gap": 8, "lead_gap": 24}}),
  Situation("on_ramp", "A vehicle joins from the slip road at the wrong speed.", on_ramp, {
    "100_car": {"v": 100, "start": 60, "end": 90, "gap": 70}, "120_car": {"v": 120, "start": 70, "end": 100, "gap": 95},
    "100_truck": {"v": 100, "start": 50, "end": 70, "gap": 100, "kind": "truck"}, "80_scooter_speed": {"v": 80, "start": 35, "end": 50, "gap": 65}}),
  Situation("side_by_side_merge", "The slip road ends with a car right beside us.", side_by_side, {
    "60": {"v": 60, "gap": 1}, "90": {"v": 90, "gap": 2}, "110": {"v": 110, "gap": 3}}),
  Situation("lane_ends", "Three cars move over because their lane ends, then slow down.", lane_ends, {
    "60": {"v": 60, "gap": 20}, "80": {"v": 80, "gap": 26}, "100": {"v": 100, "gap": 32}}),
  Situation("straddles_line", "A slower vehicle drives on the line between the lanes.", straddles_line, {
    "60": {"v": 60, "slower": 20, "d": 1.7}, "90": {"v": 90, "slower": 25, "d": 1.6}, "100_truck": {"v": 100, "slower": 30, "d": 2.0, "kind": "truck"},
    "80_far_side": {"v": 80, "slower": 20, "d": 1.85}}),
  Situation("cut_in_while_tailgated", "A car cuts in while somebody follows too closely.", with_tail, {
    "70": {"v": 70, "gap": 30, "slower": 15, "behind": 11}, "100": {"v": 100, "gap": 40, "slower": 18, "behind": 14},
    "120": {"v": 120, "gap": 50, "slower": 20, "behind": 16}}),
  Situation("leaves_layby", "A parked vehicle pulls out and builds up speed.", leaves_layby, {
    "50": {"v": 50, "gap": 45, "accel": 1.5}, "80": {"v": 80, "gap": 90, "accel": 1.8}, "60_van": {"v": 60, "gap": 60, "accel": 1.2, "kind": "van"},
    "80_truck": {"v": 80, "gap": 110, "accel": 0.6, "kind": "truck"}}),
]
