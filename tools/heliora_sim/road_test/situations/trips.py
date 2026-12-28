"""Longer drives where one thing follows another, so that what is left over from one event meets the next."""
from __future__ import annotations

from typing import Any

from tools.heliora_sim.physics import make_curve_road
from tools.heliora_sim.road_test.situations.build import Situation, headway, user
from tools.heliora_sim.road_test.world import KPH, LANE_M, At, Cross, Gap, Shift, Speed, Then, Tta


def rush_hour(v: float, crawl: float, weather: str = "day") -> dict[str, Any]:
  """Cut-in, slow wave, a truck that moves over, a crawl and the road opens."""
  lead = user("lead", headway(v), v, steps=[
    (At(12), Speed(0.7 * v * KPH, 1.2)), (Then(12), Speed(v * KPH, 0.8)), (Then(16), Speed(crawl * KPH, 1.5)), (Then(20), Speed(0.0, 1.0)),
    (Then(8), Speed(0.8 * v * KPH, 1.2))])
  cutter = user("cutter", 22, v + 4, LANE_M, [(At(4), Shift(0, 3)), (Then(8), Speed(0.7 * v * KPH, 1.2)), (Then(3), Shift(-LANE_M, 3))])
  return {"v_kph": v, "actors": [cutter, lead], "duration": 85, "weather": weather, "must_go": True}


def town_drive(v: float, weather: str = "day") -> dict[str, Any]:
  """A car pulls out, a bus stops, a cyclist wobbles and a taxi stops half in the lane."""
  out = user("pulls_out", 90, 0, -5.5, [(Tta(4.5), Shift(0, 2.6)), (Then(0.6), Speed(v * KPH, 1.6)), (Then(14), Shift(-6, 3))])
  bus = user("bus", 430, 0, 0, [(Gap(12), Speed(0, 1)), (Then(8), Speed(v * KPH, 0.9)), (Then(12), Shift(-6, 4))], "bus")
  bike = user("cyclist", 900, 17, -2.0, [(Tta(3.5), Shift(-0.7, 1.5)), (Then(4), Shift(-2.4, 2))], "bicycle")
  return {"v_kph": v, "actors": [out, bus, bike], "duration": 95, "weather": weather, "must_go": True}


def school_run(v: float) -> dict[str, Any]:
  """A car leaves its parking space, children cross, and a parent stops without warning."""
  parked = user("parked", 80, 0, -3.0, [(Gap(35), Speed(v * KPH, 1.3)), (Then(0.5), Shift(0, 3)), (Then(14), Speed(0, 2.5)), (Then(12), Speed(v * KPH, 1.3))])
  children = [user(f"child{i}", 520 + i, 0, 5 + i, [(Tta(5.5), Cross(-7, 1.4))], "pedestrian") for i in range(3)]
  return {"v_kph": v, "actors": [parked, *children], "duration": 85, "must_go": True}


def night_highway(v: float) -> dict[str, Any]:
  """A slow truck, a car that sweeps across and an unlit van half in the lane, all in the dark."""
  truck = user("truck", 260, 65, 0, [(Gap(38), Shift(-LANE_M, 5))], "truck")
  sweep = user("sweeper", 500, v - 35, 2 * LANE_M, [(Gap(45), Shift(-LANE_M, 6))])
  van = user("van", 2100 if v < 110 else 2500, 0, -1.5, kind="van")
  return {"v_kph": v, "actors": [truck, sweep, van], "duration": 105, "weather": "night"}


def ramp_to_highway(v: float) -> dict[str, Any]:
  """From standstill round a ramp behind a hesitant lead, then up to speed with a truck beside."""
  lead = user("lead", 6, 0, steps=[(At(2), Speed(45 * KPH, 1.2)), (Then(14), Speed(25 * KPH, 1.5)), (Then(6), Speed(v * KPH, 1.3))])
  truck = user("truck", 420, 80, LANE_M, kind="truck", hazard=False)
  return {"v_kph": 0, "set_kph": v, "actors": [lead, truck], "road": make_curve_road(120, 30, 60, 160), "duration": 60, "must_go": True}


def truck_road(v: float) -> dict[str, Any]:
  """One truck after another: catch up, it moves over, the next one is slower."""
  trucks = [
    user(f"truck{i}", 130 + 330 * i, 75 - 12 * i, 0, [(Gap(40), Speed((70 - 12 * i) * KPH, 0.5)), (Then(5), Shift(-LANE_M, 5))], "truck")
    for i in range(4)
  ]
  return {"v_kph": v, "actors": trucks, "duration": 90, "must_go": True}


def quiet_road(v: float, weather: str = "day") -> dict[str, Any]:
  """Two minutes with traffic only in the other lanes: nothing should happen."""
  others = [user(f"other{i}", 60 + 130 * i, v - 20 + 7 * (i % 4), LANE_M if i % 2 else -LANE_M, hazard=False) for i in range(8)]
  return {"v_kph": v, "actors": others, "duration": 120, "weather": weather, "no_brake": True}


SITUATIONS = [
  Situation("rush_hour_trip", "Cut-in, traffic waves, a crawl, a stop and an open road.", rush_hour, {
    "80": {"v": 80, "crawl": 20}, "100": {"v": 100, "crawl": 25}, "100_night": {"v": 100, "crawl": 25, "weather": "night"}}),
  Situation("town_trip", "A car pulls out, a bus stops and a cyclist swerves.", town_drive, {
    "50": {"v": 50}, "40": {"v": 40}, "50_night": {"v": 50, "weather": "night"}}),
  Situation("school_trip", "Parked cars, children crossing and a sudden stop.", school_run, {"30": {"v": 30}, "40": {"v": 40}}),
  Situation("night_highway_trip", "Slow truck, sweeping car and an unlit van in the dark.", night_highway, {"100": {"v": 100}, "120": {"v": 120}}),
  Situation("ramp_to_highway_trip", "Up a ramp behind a hesitant lead and onto the highway.", ramp_to_highway, {"100": {"v": 100}, "120": {"v": 120}}),
  Situation("truck_road_trip", "Four trucks, each slower than the last.", truck_road, {"100": {"v": 100}, "110": {"v": 110}}),
  Situation("quiet_trip", "Two minutes with traffic only in the lanes beside us.", quiet_road,
    {"100": {"v": 100}, "120": {"v": 120}, "80_night": {"v": 80, "weather": "night"}}),
]
