"""Curves with traffic, slippery roads, hills, darkness, haze and unmarked speed bumps."""
from __future__ import annotations

from typing import Any

from tools.heliora_sim.physics import make_curve_road
from tools.heliora_sim.road_test.situations.build import Situation, headway, user
from tools.heliora_sim.road_test.world import KPH, At, Speed


def queue_in_curve(v: float, radius: float, sight: float, direction: int = 1, queue_kph: float = 0) -> dict[str, Any]:
  cars = [user(f"queue{i}", 230 + 8 * i, queue_kph, sight_m=sight) for i in range(3)]
  return {"v_kph": v, "actors": cars, "road": make_curve_road(radius, 60, 60, 800, direction), "duration": 24}


def slow_lead_in_curve(v: float, slow: float, radius: float, kind: str = "car") -> dict[str, Any]:
  return {"v_kph": v, "actors": [user("slow", 160, slow, kind=kind, sight_m=95)], "road": make_curve_road(radius, 50, 70, 900, -1), "duration": 24}


def exit_ramp_queue(v: float, queue_gap: float) -> dict[str, Any]:
  cars = [user(f"queue{i}", queue_gap + 8 * i, 0, sight_m=100) for i in range(3)]
  return {"v_kph": v, "set_kph": 50, "actors": cars, "road": make_curve_road(120, 90, 70, 300, -1), "duration": 26}


def slippery(v: float, friction: float, end: float, brake: float, weather: str = "day") -> dict[str, Any]:
  lead = user("lead", headway(v, 1.8), v, steps=[(At(3.0), Speed(end * KPH, brake))])
  return {"v_kph": v, "actors": [lead], "friction": friction, "weather": weather, "duration": 24}


def stopped_in_dark(v: float, weather: str, kind: str = "car", d: float = 0.0) -> dict[str, Any]:
  return {"v_kph": v, "actors": [user("stopped", 260, 0, d, kind=kind)], "weather": weather, "duration": 24}


def downhill(v: float, grade: float, slow: float) -> dict[str, Any]:
  return {"v_kph": v, "actors": [user("slow", 170, slow, kind="truck")], "grade": -grade, "duration": 24}


def hill_start(grade: float, wait: float) -> dict[str, Any]:
  lead = user("lead", 5, 0, steps=[(At(wait), Speed(50 * KPH, 1.2))], hazard=False)
  return {"v_kph": 0, "set_kph": 60, "actors": [lead], "grade": grade, "duration": wait + 18, "must_go": True}


def free_hill(v: float, grade: float) -> dict[str, Any]:
  return {"v_kph": v, "grade": grade, "duration": 25, "no_brake": True}


def side_wind(v: float, wind: float, radius: float = 0) -> dict[str, Any]:
  road = {"road": make_curve_road(radius, 60, 80, 700)} if radius else {}
  return {"v_kph": v, "wind": wind, "duration": 20, "no_brake": True} | road


def unmarked_bump(v: float, bumps: tuple[float, ...], weather: str = "day") -> dict[str, Any]:
  return {"v_kph": v, "bumps": bumps, "weather": weather, "duration": 18}


def fog_bank(v: float, slow: float, sight: float) -> dict[str, Any]:
  cars = [user("first", 240, slow, sight_m=sight), user("second", 275, max(0, slow - 15), sight_m=sight)]
  return {"v_kph": v, "actors": cars, "weather": "haze", "duration": 26}


def wide_open(v: float, set_kph: float) -> dict[str, Any]:
  return {"v_kph": v, "set_kph": set_kph, "duration": 25, "mild": True}


SITUATIONS = [
  Situation("queue_in_curve", "A queue is hidden by the inside of a curve.", queue_in_curve, {
    "60_r180": {"v": 60, "radius": 180, "sight": 65}, "80_r300": {"v": 80, "radius": 300, "sight": 95},
    "90_r450_right": {"v": 90, "radius": 450, "sight": 110, "direction": -1},
    "80_r300_crawling": {"v": 80, "radius": 300, "sight": 80, "queue_kph": 12}}),
  Situation("slow_lead_in_curve", "Catching up with slow traffic inside a curve.", slow_lead_in_curve, {
    "80_car": {"v": 80, "slow": 45, "radius": 320}, "100_truck": {"v": 100, "slow": 60, "radius": 500, "kind": "truck"},
    "60_bicycle_speed": {"v": 60, "slow": 20, "radius": 180}}),
  Situation("exit_ramp_queue", "The exit ramp bends and traffic is standing on it.", exit_ramp_queue, {
    "70": {"v": 70, "queue_gap": 210}, "80": {"v": 80, "queue_gap": 230}, "60_short": {"v": 60, "queue_gap": 170}}),
  Situation("slippery_road", "The lead brakes on a road with little grip.", slippery, {
    "80_rain": {"v": 80, "friction": 0.5, "end": 25, "brake": 2.0, "weather": "haze"}, "60_first_rain": {"v": 60, "friction": 0.35, "end": 0, "brake": 2.0},
    "80_sand": {"v": 80, "friction": 0.3, "end": 30, "brake": 1.8}, "50_sand": {"v": 50, "friction": 0.25, "end": 0, "brake": 1.6}}),
  Situation("stopped_in_the_dark", "A vehicle without lights stands in the lane.", stopped_in_dark, {
    "50_night": {"v": 50, "weather": "night"}, "70_night": {"v": 70, "weather": "night"}, "90_night_truck": {"v": 90, "weather": "night", "kind": "truck"},
    "60_haze": {"v": 60, "weather": "haze"}, "70_night_half_in_lane": {"v": 70, "weather": "night", "d": -1.4}}),
  Situation("downhill_slow_truck", "Going downhill towards a truck in low gear.", downhill, {
    "80": {"v": 80, "grade": 0.07, "slow": 35}, "100": {"v": 100, "grade": 0.05, "slow": 50}, "60_steep": {"v": 60, "grade": 0.10, "slow": 25}}),
  Situation("hill_start", "Moving off uphill behind a lead.", hill_start, {
    "5_percent": {"grade": 0.05, "wait": 3}, "10_percent": {"grade": 0.10, "wait": 3}, "8_percent_after_20_s": {"grade": 0.08, "wait": 20}}),
  Situation("open_hill", "Holding speed on a hill with nobody ahead.", free_hill, {
    "100_up": {"v": 100, "grade": 0.06}, "100_down": {"v": 100, "grade": -0.06}, "60_down_steep": {"v": 60, "grade": -0.10}}),
  Situation("side_wind", "Holding the lane in a gusty side wind.", side_wind, {
    "100": {"v": 100, "wind": 0.8}, "120": {"v": 120, "wind": -0.8}, "100_in_curve": {"v": 100, "wind": 0.6, "radius": 500}}),
  Situation("unmarked_speed_bump", "A speed bump with no sign and no paint.", unmarked_bump, {
    "40": {"v": 40, "bumps": (100.0,)}, "60": {"v": 60, "bumps": (180.0,)}, "50_night": {"v": 50, "bumps": (140.0,), "weather": "night"},
    "40_two_in_a_row": {"v": 40, "bumps": (100.0, 130.0)}}),
  Situation("fog_bank", "Traffic crawls inside a fog bank.", fog_bank, {
    "60": {"v": 60, "slow": 20, "sight": 55}, "80": {"v": 80, "slow": 30, "sight": 55}, "100": {"v": 100, "slow": 40, "sight": 58}}),
  Situation("speeding_up", "Reaching the set speed on an empty road.", wide_open, {
    "0_to_60": {"v": 0, "set_kph": 60}, "60_to_100": {"v": 60, "set_kph": 100}, "100_to_60_set_lower": {"v": 100, "set_kph": 60}}),
]
