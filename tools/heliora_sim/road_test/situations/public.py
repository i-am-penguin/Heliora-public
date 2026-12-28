"""Tests that others already use for driver assistance, run here with the whole car.

- openpilot (MIT): speeds, gaps and wrong model predictions of the adversarial cases in
  openpilot/selfdrive/test/longitudinal_maneuvers/test_longitudinal.py. Those drive the planner alone.
- Euro NCAP: speeds, overlaps, headways and braking from the AEB Car-to-Car test protocol v4.3 and the AEB/LSS VRU test
  protocol v4.5. Nothing is copied but the numbers. Each target starts where it reaches the impact point when the car does
  not brake. Left out: the head-on tests, where braking can't prevent the hit, and those where our car turns.
"""
from __future__ import annotations

from typing import Any

from tools.heliora_sim.physics import MODEL_Y_WIDTH_M
from tools.heliora_sim.road_test.situations.build import Situation, user
from tools.heliora_sim.road_test.world import KPH, At, Cross, Fault, Speed, Tta

MPS = 3.6  # openpilot's cases are in m/s


def wrong_prediction(accel: float) -> tuple[Fault, ...]:
  return (Fault("lead_accel", 0, 99, accel),)


def approach(v: float, lead: float, gap: float, accel: float) -> dict[str, Any]:
  return {"v_kph": v * MPS, "actors": [user("lead", gap, lead * MPS)], "duration": 40 if lead else 25, "faults": wrong_prediction(accel)}


def brakes_hard(v: float, gap: float, brake: float, accel: float) -> dict[str, Any]:
  lead = user("lead", gap, v * MPS, steps=[(At(8), Speed(0, brake))])
  return {"v_kph": v * MPS, "actors": [lead], "duration": 18 + v / brake, "faults": wrong_prediction(accel)}


def stands_behind(gap: float, accel: float) -> dict[str, Any]:
  # standing still already, so doing nothing hits nobody; creeping into the lead would
  return {"v_kph": 0, "set_kph": 60, "actors": [user("lead", gap, 0)], "duration": 20, "faults": wrong_prediction(accel), "mild": True}


def ncap_rear(v: float, target: float = 0, overlap: float = 1.0, kind: str = "car") -> dict[str, Any]:
  """CCRs, CCRm, CMRs. The overlap is a share of our width; a negative one is on the other side."""
  side = (1.0 - abs(overlap)) * MODEL_Y_WIDTH_M * (1 if overlap > 0 else -1)
  return {"v_kph": v, "actors": [user("target", (v - target) * KPH * 8, target, side, kind=kind)], "duration": 20}


def ncap_braking(gap: float, brake: float, kind: str = "car") -> dict[str, Any]:
  """CCRb, CMRb. Both drive 50 km/h."""
  return {"v_kph": 50, "actors": [user("target", gap, 50, steps=[(At(3), Speed(0, brake))], kind=kind)], "duration": 20}


def ncap_crossing(v: float, target: float, kind: str, side: int, start: float, where: float = 0.5, weather: str = "day",
                  parked: bool = False) -> dict[str, Any]:
  """CPFA, CPNA, CPNCO, CBFA, CBNA, CBNAO, CCCscp. side -1 comes from the kerb; where is the impact point across our width."""
  gap, speed = v * KPH * 8, target * KPH
  hit = side * (0.5 - where) * MODEL_Y_WIDTH_M
  size = {"car": {"length": 1.9, "width": 4.6}, "bicycle": {"length": 0.6, "width": 1.8}}.get(kind, {})
  target_user = user("target", gap, 0, side * start, [(Tta(abs(side * start - hit) / speed), Cross(-side * 12, speed))], kind, **size)
  actors = [target_user]
  if parked:  # a larger car and then a smaller one, next to the place where the target steps out
    actors += [user("parked_small", gap - 5.3, 0, -2.9, hazard=False, length=4.3, width=1.8),
               user("parked_large", gap - 10.0, 0, -2.9, hazard=False, length=4.5, width=1.85)]
  return {"v_kph": v, "actors": actors, "duration": 16, "weather": weather}


SITUATIONS = [
  Situation("openpilot_stopped_lead", "A lead that stands still while the driving model predicts that it pulls away.", approach, {
    f"{v}ms_from_{gap}_predicts_{a}": {"v": v, "lead": 0, "gap": gap, "accel": a} for v, gap in ((30, 200), (15, 70), (8, 25)) for a in (1, 4)}),
  Situation("openpilot_slower_lead", "A slower lead while the driving model predicts that it speeds up.", approach, {
    f"{v}ms_to_{lead}ms_predicts_{a}": {"v": v, "lead": lead, "gap": gap, "accel": a}
    for v, lead, gap in ((30, 15, 100), (25, 10, 80), (20, 10, 60)) for a in (1, 4)}),
  Situation("openpilot_cut_in", "A slower car right in front while the driving model predicts that it speeds up.", approach, {
    f"{v}ms_to_{lead}ms_predicts_{a}": {"v": v, "lead": lead, "gap": gap, "accel": a}
    for v, lead, gap in ((10, 5, 12), (20, 15, 21), (30, 25, 30)) for a in (1, 4)}),
  Situation("openpilot_lead_brakes_hard", "The lead brakes to a stop while the driving model predicts that it does not.", brakes_hard, {
    f"{v}ms_at_{str(brake).replace('.', '_')}_predicts_{a}": {"v": v, "gap": gap, "brake": brake, "accel": a}
    for v, gap, brake in ((10, 20, 2), (10, 20, 3.5), (20, 35, 2), (20, 35, 3.5), (30, 50, 2), (30, 50, 3.5), (30, 80, 5)) for a in (0, 2)}),
  Situation("openpilot_stands_behind_lead", "Standing behind a lead that does not go, while the driving model predicts that it does.", stands_behind, {
    f"gap_{gap}_predicts_{a}": {"gap": gap, "accel": a} for gap in (6, 4) for a in (1, 4)}),
  Situation("ncap_ccrs", "Euro NCAP: a stationary car, in line or half to one side.", ncap_rear, {
    "30": {"v": 30}, "50": {"v": 50}, "80": {"v": 80}, "50_half_left": {"v": 50, "overlap": 0.5}, "80_half_right": {"v": 80, "overlap": -0.5}}),
  Situation("ncap_ccrm", "Euro NCAP: a car at 20 km/h, in line or half to one side.", ncap_rear, {
    "50": {"v": 50, "target": 20}, "80": {"v": 80, "target": 20}, "80_half_left": {"v": 80, "target": 20, "overlap": 0.5}}),
  Situation("ncap_ccrb", "Euro NCAP: the car in front brakes from 50 km/h, 12 m or 40 m ahead.", ncap_braking, {
    f"{gap}_m_at_{brake}": {"gap": gap, "brake": brake} for gap in (12, 40) for brake in (2, 6)}),
  Situation("ncap_cccscp", "Euro NCAP: a car crosses straight over the junction.", ncap_crossing, {
    f"{v}_target_{t}": {"v": v, "target": t, "kind": "car", "side": side, "start": 40.0} for v, t, side in ((30, 30, 1), (50, 40, -1), (60, 60, 1))}),
  Situation("ncap_cpfa", "Euro NCAP: an adult runs over the road from the far side at 8 km/h.", ncap_crossing, {
    f"{v}_{w}": {"v": v, "target": 8, "kind": "pedestrian", "side": 1, "start": 6.0, "weather": w} for v, w in ((30, "day"), (50, "day"), (50, "night"))}),
  Situation("ncap_cpna", "Euro NCAP: an adult walks from the kerb at 5 km/h and is hit by the near or the far edge of the car.", ncap_crossing, {
    f"{v}_{where}_{w}": {"v": v, "target": 5, "kind": "pedestrian", "side": -1, "start": 4.0, "where": where / 100, "weather": w}
    for v, where, w in ((40, 25, "day"), (40, 75, "day"), (60, 75, "night"))}),
  Situation("ncap_cpnco", "Euro NCAP: a child runs out between parked cars at 5 km/h.", ncap_crossing, {
    f"{v}_{w}": {"v": v, "target": 5, "kind": "pedestrian", "side": -1, "start": 4.0, "parked": True, "weather": w}
    for v, w in ((30, "day"), (50, "day"), (30, "night"))}),
  Situation("ncap_cpla", "Euro NCAP: an adult walks along the lane, away from the car, at 5 km/h.", ncap_rear, {
    "50_day": {"v": 50, "target": 5, "overlap": 0.75, "kind": "pedestrian"}, "60_edge": {"v": 60, "target": 5, "overlap": 0.6, "kind": "pedestrian"}}),
  Situation("ncap_cbfa", "Euro NCAP: a cyclist crosses from the far side at 20 km/h.", ncap_crossing, {
    f"{v}": {"v": v, "target": 20, "kind": "bicycle", "side": 1, "start": 17.0} for v in (30, 50)}),
  Situation("ncap_cbna", "Euro NCAP: a cyclist crosses from the kerb at 15 km/h, in the open or from behind parked cars.", ncap_crossing, {
    "30": {"v": 30, "target": 15, "kind": "bicycle", "side": -1, "start": 17.0}, "60": {"v": 60, "target": 15, "kind": "bicycle", "side": -1, "start": 17.0},
    "40_hidden": {"v": 40, "target": 15, "kind": "bicycle", "side": -1, "start": 17.0, "parked": True}}),
  Situation("ncap_cbla", "Euro NCAP: a cyclist rides ahead in the lane at 10 km/h.", ncap_rear, {
    "40": {"v": 40, "target": 10, "kind": "bicycle"}, "60_edge": {"v": 60, "target": 10, "overlap": 0.75, "kind": "bicycle"}}),
  Situation("ncap_cmrs", "Euro NCAP: a stationary motorcycle.", ncap_rear, {"40": {"v": 40, "kind": "motorcycle"}, "60": {"v": 60, "kind": "motorcycle"}}),
  Situation("ncap_cmrb", "Euro NCAP: the motorcycle in front brakes at 4 m/s^2 from 50 km/h, 12 m or 40 m ahead.", ncap_braking, {
    f"{gap}_m": {"gap": gap, "brake": 4, "kind": "motorcycle"} for gap in (12, 40)}),
]
