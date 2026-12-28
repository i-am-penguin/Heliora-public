"""What the car does when the camera is wrong: gaps, flicker, phantoms, frozen pictures and measuring errors."""
from __future__ import annotations

from typing import Any

from tools.heliora_sim.road_test.situations.build import Situation, headway, user
from tools.heliora_sim.road_test.world import KPH, LANE_M, At, Fault, Shift, Speed, Then


def braking_lead(v: float, end: float, fault: Fault, brake: float = 1.8, gap_s: float = 1.6) -> dict[str, Any]:
  lead = user("lead", headway(v, gap_s), v, steps=[(At(3.0), Speed(end * KPH, brake))])
  return {"v_kph": v, "actors": [lead], "faults": (fault,), "duration": 22}


def steady_lead(v: float, fault: Fault) -> dict[str, Any]:
  return {"v_kph": v, "actors": [user("lead", headway(v), v, hazard=False)], "faults": (fault,), "duration": 18, "no_brake": True}


def ghost(v: float, distance: float, duration: float, lead: bool = False) -> dict[str, Any]:
  actors = [user("lead", headway(v), v, hazard=False)] if lead else []
  return {"v_kph": v, "actors": actors, "faults": (Fault("ghost", 4.0, duration, distance),), "duration": 14, "no_brake": True}


def stopped_car(v: float, fault: Fault, weather: str = "day") -> dict[str, Any]:
  return {"v_kph": v, "actors": [user("stopped", 200, 0)], "faults": (fault,), "weather": weather, "duration": 24}


def cut_in(v: float, fault: Fault) -> dict[str, Any]:
  car = user("cutter", 30, v - 12, LANE_M, [(At(2.0), Shift(0, 3.0)), (Then(3.5), Speed((v - 25) * KPH, 1.2))])
  return {"v_kph": v, "actors": [car], "faults": (fault,), "duration": 18}


def standing(fault: Fault) -> dict[str, Any]:
  """Waiting behind a lead that never moves: losing sight of it must not start the car."""
  return {"v_kph": 0, "set_kph": 60, "actors": [user("lead", 5, 0)], "faults": (fault,), "duration": 14}


SITUATIONS = [
  Situation("lead_lost_while_following", "The camera loses a steady lead for a moment.", steady_lead, {
    "60_half_second": {"v": 60, "fault": Fault("dropout", 5, 0.5)}, "100_one_second": {"v": 100, "fault": Fault("dropout", 5, 1.0)},
    "100_three_seconds": {"v": 100, "fault": Fault("dropout", 5, 3.0)}}),
  Situation("lead_lost_while_it_brakes", "The camera loses the lead just as it brakes.", braking_lead, {
    "60_one_second": {"v": 60, "end": 20, "fault": Fault("dropout", 3.5, 1.0)}, "80_one_second": {"v": 80, "end": 30, "fault": Fault("dropout", 4, 1.0)},
    "100_two_seconds": {"v": 100, "end": 50, "fault": Fault("dropout", 4, 2.0)}, "50_to_stop": {"v": 50, "end": 0, "fault": Fault("dropout", 5, 1.5)}}),
  Situation("lead_flickers", "The camera sees the lead only every other moment.", braking_lead, {
    "60": {"v": 60, "end": 20, "fault": Fault("flicker", 1, 15)}, "90": {"v": 90, "end": 45, "fault": Fault("flicker", 1, 15)},
    "110": {"v": 110, "end": 60, "fault": Fault("flicker", 1, 15)}}),
  Situation("phantom_object", "The camera reports something that is not there.", ghost, {
    "60_one_frame": {"v": 60, "distance": 40, "duration": 0.05}, "100_two_tenths": {"v": 100, "distance": 60, "duration": 0.2},
    "100_half_second": {"v": 100, "distance": 70, "duration": 0.5}, "120_one_second": {"v": 120, "distance": 90, "duration": 1.0},
    "80_in_traffic": {"v": 80, "distance": 20, "duration": 0.2, "lead": True}}),
  Situation("frozen_picture", "The camera repeats its last result while the lead brakes.", braking_lead, {
    "60_half_second": {"v": 60, "end": 20, "fault": Fault("frozen", 3, 0.5)}, "80_one_second": {"v": 80, "end": 30, "fault": Fault("frozen", 3, 1.0)},
    "100_one_second": {"v": 100, "end": 50, "fault": Fault("frozen", 3, 1.0)}}),
  Situation("distance_too_long", "The camera reads the distance too long.", braking_lead, {
    "60_by_20_percent": {"v": 60, "end": 0, "fault": Fault("range_scale", 0, 99, 1.2)},
    "100_by_15_percent": {"v": 100, "end": 50, "fault": Fault("range_scale", 0, 99, 1.15)},
    "80_by_30_percent": {"v": 80, "end": 30, "fault": Fault("range_scale", 0, 99, 1.3)}}),
  Situation("distance_too_short", "The camera reads the distance to a steady lead too short.", steady_lead, {
    "60_by_15_percent": {"v": 60, "fault": Fault("range_scale", 5, 3, 0.85)}, "110_by_15_percent": {"v": 110, "fault": Fault("range_scale", 5, 3, 0.85)}}),
  Situation("stopped_car_seen_moving", "A standing car is reported as moving slowly.", stopped_car, {
    "50_by_10_kph": {"v": 50, "fault": Fault("speed_bias", 0, 99, 2.8)}, "70_by_10_kph": {"v": 70, "fault": Fault("speed_bias", 0, 99, 2.8)},
    "60_until_close": {"v": 60, "fault": Fault("speed_bias", 0, 9, 5.0)}}),
  Situation("stopped_car_seen_late", "The camera finds a standing car only when it is close.", stopped_car, {
    "50_day": {"v": 50, "fault": Fault("dropout", 0, 10.5)}, "70_day": {"v": 70, "fault": Fault("dropout", 0, 6.5)},
    "60_night": {"v": 60, "fault": Fault("dropout", 0, 8.5), "weather": "night"}}),
  Situation("cut_in_during_dropout", "The camera drops out while a car cuts in.", cut_in, {
    "80": {"v": 80, "fault": Fault("dropout", 2.5, 1.0)}, "100": {"v": 100, "fault": Fault("dropout", 2.5, 1.0)},
    "120": {"v": 120, "fault": Fault("dropout", 3.0, 0.8)}}),
  Situation("standing_and_lead_lost", "Standing close behind a lead, the camera loses it.", standing, {
    "one_second": {"fault": Fault("dropout", 5, 1.0)}, "three_seconds": {"fault": Fault("dropout", 5, 3.0)}, "flicker": {"fault": Fault("flicker", 3, 8)}}),
]
