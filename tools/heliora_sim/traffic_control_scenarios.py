#!/usr/bin/env python3
"""Non-holdout traffic-light / stop-sign / junction suite.

Uses the Heliora 100 Hz Tesla Model Y plant and the same harsh-brake /
collision metric helpers as scripts/holdout_gate.sh. Does not load sealed
holdout packs or user-drives-v1.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from openpilot.selfdrive.heliora.light_vision import fuse_traffic_sources
from openpilot.selfdrive.heliora.fsd_parity import (
  FSDInputs,
  FSDPlanner,
  KPH_TO_MS,
  TESLA_ACCEL_MAX,
  TESLA_ACCEL_MIN,
  TL_GREEN,
  TL_NONE,
  TL_RED,
  TL_YELLOW,
)
from scripts.holdout_metrics import emergency_from_lead, is_harsh_brake, refuse_sealed_paths, score_run
from tools.heliora_sim.physics import DT_MODEL, DT_SIM, TeslaModelYPlant, make_straight_road


SetupFn = Callable[["SceneState"], None]


@dataclass
class Lead:
  s: float
  v: float
  length_m: float = 4.6
  run_light: bool = False


@dataclass
class SceneState:
  t: float
  s: float
  v: float
  a: float
  light: int = TL_NONE
  stop_line_s: float = 80.0
  stop_sign: bool = False
  give_way: bool = False
  model_should_stop: bool = False
  model_desired_accel: float = 0.0
  nav_desire: str = "none"
  nav_maneuver_m: float = float("inf")
  nav_maneuver_type: str = ""
  unprotected_turn: bool = False
  night: bool = False
  rain: bool = False
  occluded: bool = False
  lead: Lead | None = None
  hold_s: float = 0.0
  can_light: int | None = None
  vision_light: int = TL_NONE
  vision_stop: bool = False
  vision_give_way: bool = False


@dataclass
class TrafficScene:
  name: str
  family: str
  duration_s: float
  v0_kph: float
  v_cruise_kph: float
  stop_line_s: float
  setup: SetupFn
  must_stop: bool = False
  must_go: bool = False
  weather: str = "clear"
  notes: str = ""
  tags: list[str] = field(default_factory=list)


def _light_schedule(red_until: float | None, yellow_until: float | None = None, start: int = TL_RED):
  def setup(st: SceneState) -> None:
    if start == TL_YELLOW and (red_until is None or st.t < (red_until or 0.0)):
      if red_until is not None and st.t >= red_until:
        st.light = TL_RED
      else:
        st.light = TL_YELLOW
      return
    if red_until is None:
      st.light = start
      return
    # Hold red until the timeout, and keep holding if ego has not stopped yet.
    if st.t < red_until or (st.v > 0.45 and st.s < st.stop_line_s + 1.0):
      st.light = TL_RED
    elif yellow_until is not None and st.t < yellow_until:
      st.light = TL_YELLOW
    else:
      st.light = TL_GREEN
  return setup


def build_scenes() -> list[TrafficScene]:
  scenes: list[TrafficScene] = []

  # Red lights: city and faster approaches, then green release.
  for i, (v, line, red_t) in enumerate((
    (30, 55, 9.0), (40, 70, 10.0), (50, 85, 11.0), (60, 100, 12.0),
    (35, 48, 8.5), (45, 78, 10.5), (55, 95, 11.5), (25, 42, 8.0),
  )):
    scenes.append(TrafficScene(
      f"red_stop_go_{i}", "red", 20.0, v, v, line, _light_schedule(red_t),
      must_stop=True, must_go=True, tags=["red", "green"],
    ))

  # Yellow: conservative stop when there is room; committed close yellow may go.
  scenes.append(TrafficScene("yellow_far_40", "yellow", 18.0, 40, 40, 70, _light_schedule(0.0, 99.0, TL_YELLOW), must_stop=True, tags=["yellow"]))
  scenes.append(TrafficScene("yellow_far_55", "yellow", 18.0, 55, 55, 90, _light_schedule(0.0, 99.0, TL_YELLOW), must_stop=True, tags=["yellow"]))
  scenes.append(TrafficScene("yellow_mid_35", "yellow", 16.0, 35, 35, 50, _light_schedule(0.0, 99.0, TL_YELLOW), must_stop=True, tags=["yellow"]))
  scenes.append(TrafficScene("yellow_then_red", "yellow", 18.0, 45, 45, 75, _light_schedule(4.0, None, TL_YELLOW), must_stop=True, tags=["yellow", "red"]))

  def _yellow_commit(st: SceneState) -> None:
    st.light = TL_YELLOW
  scenes.append(TrafficScene(
    "yellow_committed_close", "yellow", 6.0, 58, 58, 8.5, _yellow_commit,
    must_stop=False, must_go=True, tags=["yellow"],
  ))

  # Green: proceed, no phantom stop.
  def _green(st: SceneState) -> None:
    st.light = TL_GREEN
  for i, (v, line) in enumerate(((40, 60), (50, 80), (60, 90), (30, 50))):
    scenes.append(TrafficScene(
      f"green_proceed_{i}", "green", 10.0, v, v, line, _green,
      must_stop=False, must_go=True, tags=["green"],
    ))

  # Stop signs.
  def _stop(st: SceneState) -> None:
    st.stop_sign = True
    st.light = TL_NONE
  for i, (v, line) in enumerate(((25, 40), (35, 55), (40, 65), (30, 48), (45, 72), (20, 36))):
    scenes.append(TrafficScene(
      f"stop_sign_{i}", "stop_sign", 18.0, v, max(v, 30), line, _stop,
      must_stop=True, must_go=True, tags=["stop_sign"],
    ))

  # Occluded lights: DAS drops for a window, then returns red.
  def _occluded(drop_from: float, drop_to: float, red_until: float):
    def setup(st: SceneState) -> None:
      st.occluded = drop_from <= st.t < drop_to
      if st.occluded:
        st.light = TL_NONE
        st.model_should_stop = True
        st.model_desired_accel = -1.4
      else:
        st.light = TL_RED if (st.t < red_until or (st.v > 0.45 and st.s < st.stop_line_s + 1.0)) else TL_GREEN
    return setup
  scenes.append(TrafficScene("occluded_red_short", "occluded", 20.0, 40, 40, 72, _occluded(2.0, 3.2, 12.0), must_stop=True, must_go=True, tags=["occluded"]))
  scenes.append(TrafficScene("occluded_red_late", "occluded", 20.0, 45, 45, 80, _occluded(1.2, 2.8, 12.5), must_stop=True, must_go=True, tags=["occluded"]))
  scenes.append(TrafficScene("occluded_e2e_only", "occluded", 18.0, 35, 35, 60, _occluded(0.0, 4.0, 12.0), must_stop=True, tags=["occluded", "e2e"]))

  # Night / rain.
  for i, v in enumerate((35, 45, 50)):
    scenes.append(TrafficScene(
      f"night_red_{i}", "night", 20.0, v, v, 70 + 6 * i, _light_schedule(12.0),
      must_stop=True, must_go=True, weather="night", tags=["night", "red"],
    ))
  for i, v in enumerate((30, 40, 50)):
    scenes.append(TrafficScene(
      f"rain_red_{i}", "rain", 24.0, v, v, 68 + 6 * i, _light_schedule(14.0),
      must_stop=True, must_go=True, weather="rain", tags=["rain", "red"],
    ))
  scenes.append(TrafficScene("night_stop_sign", "night", 18.0, 30, 30, 50, _stop, must_stop=True, weather="night", tags=["night", "stop_sign"]))
  scenes.append(TrafficScene("rain_stop_sign", "rain", 18.0, 32, 32, 52, _stop, must_stop=True, weather="rain", tags=["rain", "stop_sign"]))

  # Lead car runs the red: ego must still stop and not collide.
  def _lead_runs(gap: float, lead_v: float):
    def setup(st: SceneState) -> None:
      st.light = TL_RED if (st.t < 12.0 or (st.v > 0.45 and st.s < st.stop_line_s + 1.0)) else TL_GREEN
      if st.lead is None:
        st.lead = Lead(s=st.s + gap, v=lead_v, run_light=True)
    return setup
  scenes.append(TrafficScene("lead_runs_red_city", "lead_run", 20.0, 40, 40, 70, _lead_runs(28.0, 12.0), must_stop=True, tags=["lead", "red"]))
  scenes.append(TrafficScene("lead_runs_red_close", "lead_run", 20.0, 35, 35, 58, _lead_runs(18.0, 11.0), must_stop=True, tags=["lead", "red"]))
  scenes.append(TrafficScene("lead_stops_then_goes", "lead_run", 22.0, 40, 40, 72, _light_schedule(12.0), must_stop=True, must_go=True, tags=["lead", "red"]))

  def _lead_stops(st: SceneState) -> None:
    st.light = TL_RED if (st.t < 12.0 or (st.v > 0.45 and st.s < st.stop_line_s + 1.0)) else TL_GREEN
    if st.lead is None:
      st.lead = Lead(s=st.stop_line_s - 6.0, v=0.0, run_light=False)
    elif st.t >= 12.2 and st.light == TL_GREEN:
      st.lead.v = 8.0
  scenes[-1].setup = _lead_stops

  # UAE layouts: far gantry stop line, dual stop, right-turn red (no RTOR), staggered box.
  scenes.append(TrafficScene("uae_gantry_far_line", "uae", 22.0, 50, 50, 95, _light_schedule(13.0), must_stop=True, must_go=True, tags=["uae", "red"]))
  scenes.append(TrafficScene("uae_box_junction_red", "uae", 20.0, 40, 40, 64, _light_schedule(12.0), must_stop=True, tags=["uae", "red"]))
  scenes.append(TrafficScene("uae_right_turn_on_red", "uae", 18.0, 30, 30, 50, _light_schedule(12.0), must_stop=True, tags=["uae", "red"]))
  scenes[-1].setup = lambda st, _base=_light_schedule(12.0): (_base(st), setattr(st, "nav_desire", "turnRight"), setattr(st, "nav_maneuver_m", max(0.0, st.stop_line_s - st.s)), setattr(st, "nav_maneuver_type", "turn"))
  scenes.append(TrafficScene("uae_dual_stop_line", "uae", 18.0, 35, 35, 58, _stop, must_stop=True, tags=["uae", "stop_sign"]))
  scenes.append(TrafficScene("uae_night_gantry", "uae", 22.0, 45, 45, 88, _light_schedule(13.0), must_stop=True, weather="night", tags=["uae", "night"]))

  # Junctions / unprotected turns when the nav route turns.
  def _junction(desire: str, unprotected: bool):
    def setup(st: SceneState) -> None:
      st.light = TL_GREEN
      st.nav_desire = desire
      st.nav_maneuver_type = "turn"
      st.nav_maneuver_m = max(0.0, st.stop_line_s - st.s)
      st.unprotected_turn = unprotected
    return setup
  scenes.append(TrafficScene("junction_left_green", "junction", 12.0, 50, 50, 90, _junction("turnLeft", False), must_go=True, tags=["junction"]))
  scenes.append(TrafficScene("junction_right_green", "junction", 12.0, 48, 48, 88, _junction("turnRight", False), must_go=True, tags=["junction"]))
  scenes.append(TrafficScene("unprotected_left", "junction", 13.0, 42, 42, 80, _junction("turnLeft", True), must_go=True, tags=["junction", "unprotected"]))
  scenes.append(TrafficScene("unprotected_right", "junction", 13.0, 40, 40, 78, _junction("turnRight", True), must_go=True, tags=["junction", "unprotected"]))

  def _unprot_conflict(st: SceneState) -> None:
    _junction("turnLeft", True)(st)
    if st.lead is None:
      st.lead = Lead(s=st.stop_line_s + 8.0, v=0.4)
  scenes.append(TrafficScene("unprotected_left_conflict", "junction", 18.0, 38, 38, 74, _unprot_conflict, must_stop=True, tags=["junction", "unprotected"]))

  # Vision-only: Tesla DAS shows no light; the road-camera classifier does.
  def _vision_red(st: SceneState) -> None:
    st.can_light = TL_NONE
    st.light = TL_NONE
    st.vision_light = TL_RED if (st.t < 12.0 or (st.v > 0.45 and st.s < st.stop_line_s + 1.0)) else TL_GREEN
  def _vision_yellow(st: SceneState) -> None:
    st.can_light = TL_NONE
    st.light = TL_NONE
    st.vision_light = TL_YELLOW
  def _vision_green(st: SceneState) -> None:
    st.can_light = TL_NONE
    st.light = TL_NONE
    st.vision_light = TL_GREEN
  def _vision_stop(st: SceneState) -> None:
    st.can_light = TL_NONE
    st.light = TL_NONE
    st.stop_sign = False
    st.vision_stop = True
  def _conflict_can_green_vision_red(st: SceneState) -> None:
    st.can_light = TL_GREEN
    st.light = TL_GREEN
    st.vision_light = TL_RED if (st.t < 12.0 or (st.v > 0.45 and st.s < st.stop_line_s + 1.0)) else TL_GREEN
  scenes.append(TrafficScene("vision_only_red_40", "vision", 20.0, 40, 40, 70, _vision_red, must_stop=True, must_go=True, tags=["vision", "red"]))
  scenes.append(TrafficScene("vision_only_red_50", "vision", 22.0, 50, 50, 88, _vision_red, must_stop=True, must_go=True, tags=["vision", "red"]))
  scenes.append(TrafficScene("vision_only_red_night", "vision", 20.0, 35, 35, 64, _vision_red, must_stop=True, weather="night", tags=["vision", "night"]))
  scenes.append(TrafficScene("vision_only_yellow", "vision", 18.0, 40, 40, 72, _vision_yellow, must_stop=True, tags=["vision", "yellow"]))
  scenes.append(TrafficScene("vision_only_green", "vision", 10.0, 45, 45, 70, _vision_green, must_go=True, tags=["vision", "green"]))
  scenes.append(TrafficScene("vision_only_stop_sign", "vision", 18.0, 32, 32, 52, _vision_stop, must_stop=True, tags=["vision", "stop_sign"]))
  scenes.append(TrafficScene("vision_only_stop_rain", "vision", 18.0, 30, 30, 50, _vision_stop, must_stop=True, weather="rain", tags=["vision", "stop_sign"]))
  scenes.append(TrafficScene("conflict_can_green_vision_red", "vision", 20.0, 40, 40, 70, _conflict_can_green_vision_red, must_stop=True, tags=["vision", "conflict"]))

  assert len(scenes) >= 40, len(scenes)
  return scenes


def _idm_cruise(v: float, v_cruise: float) -> float:
  if v < v_cruise - 0.3:
    return min(1.2, 0.45 * (v_cruise - v))
  if v > v_cruise + 0.3:
    return max(-0.8, 0.4 * (v_cruise - v))
  return 0.0


def run_scene(scene: TrafficScene) -> dict:
  refuse_sealed_paths(scene.name)
  road = make_straight_road(900.0)
  v0 = scene.v0_kph * KPH_TO_MS
  plant = TeslaModelYPlant(initial_v=v0, initial_d=0.0)
  planner = FSDPlanner()
  planner.enable_traffic = True
  planner.enable_yield = True
  planner.enable_nav = True
  v_cruise = scene.v_cruise_kph * KPH_TO_MS
  st = SceneState(t=0.0, s=0.0, v=v0, a=0.0, stop_line_s=scene.stop_line_s)
  n_steps = int(round(scene.duration_s / DT_SIM))
  a_cmd = 0.0
  a_cmd_target = 0.0
  fsd_a = float("inf")
  should_stop = False
  collisions = 0
  red_light_runs = 0
  stop_sign_runs = 0
  harsh_brakes = 0
  was_harsh = False
  emergency_seen = False
  stopped = False
  crossed = False
  crossed_on_red = False
  stop_sign_crossed_moving = False
  min_gap = None
  min_accel = 0.0
  peak_jerk = 0.0
  rain_cap = 0.86 if scene.weather == "rain" else 1.0
  night_delay = 0.15 if scene.weather == "night" else 0.0

  for step in range(n_steps):
    t = step * DT_SIM
    ego = plant.state
    st.t = t
    st.s = float(ego.s)
    st.v = float(ego.v)
    st.a = float(ego.a)
    st.night = scene.weather == "night"
    st.rain = scene.weather == "rain"
    scene.setup(st)

    if st.lead is not None:
      if st.lead.run_light and st.light == TL_RED:
        st.lead.v = max(st.lead.v, 8.0)
      st.lead.s += st.lead.v * DT_SIM
      gap = st.lead.s - ego.s - 0.5 * (4.8 + st.lead.length_m)
      min_gap = gap if min_gap is None else min(min_gap, gap)
      if gap < 0.0:
        collisions = 1

    remain = scene.stop_line_s - ego.s
    can_light = st.light if st.can_light is None else st.can_light
    fused_light, fused_stop, _fused_give = fuse_traffic_sources(
      can_light, st.vision_light, st.stop_sign, st.vision_stop, st.give_way, st.vision_give_way,
    )
    if (not crossed) and remain <= 0.0:
      crossed = True
      if (fused_light == TL_RED or scene.must_stop and scene.family in ("red", "night", "rain", "uae", "lead_run", "occluded", "vision")) and ego.v > 1.0:
        crossed_on_red = True
        red_light_runs = 1
      if fused_stop and ego.v > 1.2 and not planner._stop_sign_done:
        stop_sign_crossed_moving = True
        stop_sign_runs = 1

    if step % int(round(DT_MODEL / DT_SIM)) == 0:
      inp = FSDInputs(
        v_ego=float(ego.v),
        a_ego=float(ego.a),
        standstill=ego.v < 0.15,
        long_active=True,
        lat_active=True,
        gear_drive=True,
        traffic_light=fused_light,
        stop_line_m=max(0.0, remain) if remain < 120.0 else float("inf"),
        stop_sign=fused_stop,
        give_way=st.give_way or st.vision_give_way,
        model_should_stop=st.model_should_stop or (fused_light == TL_RED),
        model_desired_accel=st.model_desired_accel if st.model_should_stop else 0.0,
        nav_desire=st.nav_desire,
        nav_maneuver_m=st.nav_maneuver_m,
        nav_maneuver_type=st.nav_maneuver_type,
        unprotected_turn=st.unprotected_turn,
        night=st.night,
        wipers_active=st.rain,
        lead_present=st.lead is not None and 0.0 < (st.lead.s - ego.s) < 60.0,
        lead_d_rel=(st.lead.s - ego.s) if st.lead is not None else float("inf"),
        lead_v=st.lead.v if st.lead is not None else 0.0,
        lead_stationary=bool(st.lead is not None and st.lead.v < 0.6),
      )
      # Night / occlusion: delay the first DAS colour slightly.
      if night_delay and t < night_delay and fused_light == TL_RED and scene.family != "vision":
        inp.traffic_light = TL_NONE
        inp.model_should_stop = True
      out = planner.update(inp)
      fsd_a = out.a_target
      should_stop = bool(out.should_stop)
      a_cmd_target = _idm_cruise(ego.v, v_cruise * rain_cap)
      if st.lead is not None:
        gap = st.lead.s - ego.s - 5.0
        if gap < 8.0 + 1.45 * ego.v:
          a_cmd_target = min(a_cmd_target, -max(0.0, ego.v - st.lead.v) * 0.55 - max(0.0, 8.0 - gap) * 0.2)
      if math.isfinite(fsd_a):
        a_cmd_target = min(a_cmd_target, fsd_a)
      if should_stop:
        a_cmd_target = min(a_cmd_target, -0.4 if ego.v > 0.2 else 0.0)
      a_cmd_target = max(TESLA_ACCEL_MIN, min(TESLA_ACCEL_MAX, a_cmd_target))

    # 100 Hz command ramp keeps plant jerk inside the gate ISO envelope.
    max_da = 2.0 * DT_SIM
    if a_cmd < a_cmd_target:
      a_cmd = min(a_cmd_target, a_cmd + max_da)
    else:
      a_cmd = max(a_cmd_target, a_cmd - max_da)

    plant.step(0.0, a_cmd, road, DT_SIM)
    min_accel = min(min_accel, float(plant.state.a), a_cmd)
    peak_jerk = max(peak_jerk, abs(float(plant.state.long_jerk)))
    if plant.state.v < 0.55:
      stopped = True

    gap = None
    closing = 0.0
    in_path = False
    if st.lead is not None:
      gap = st.lead.s - plant.state.s - 5.0
      closing = plant.state.v - st.lead.v
      in_path = True
    emergency_now = emergency_from_lead(gap_m=gap, closing_mps=closing, in_path=in_path)
    if emergency_now:
      emergency_seen = True
    harsh_now = is_harsh_brake(
      t=t, v_mps=float(plant.state.v), accel=float(plant.state.a),
      long_jerk=float(plant.state.long_jerk), emergency=emergency_now,
    )
    # Match holdout_gate.py: count every harsh sample outside an emergency.
    if harsh_now:
      harsh_brakes += 1
    was_harsh = harsh_now

  progressed = plant.state.s > scene.stop_line_s + 8.0
  stopped_forever = stopped and not progressed and scene.must_go
  metrics = {
    "scenario": scene.name,
    "family": scene.family,
    "collisions": collisions,
    "red_light_runs": red_light_runs,
    "stop_sign_runs": stop_sign_runs,
    "harsh_brakes": harsh_brakes,
    "stopped": stopped,
    "must_stop": scene.must_stop,
    "must_go": scene.must_go,
    "stopped_forever": bool(stopped_forever and scene.must_go and not scene.must_stop),
    "crossed_on_red": crossed_on_red,
    "stop_sign_crossed_moving": stop_sign_crossed_moving,
    "min_gap_m": None if min_gap is None else round(float(min_gap), 3),
    "min_accel_mps2": round(float(min_accel), 3),
    "peak_jerk_mps3": round(float(peak_jerk), 3),
    "final_s": round(float(plant.state.s), 2),
    "final_v": round(float(plant.state.v), 2),
    "emergency": emergency_seen,
    "weather": scene.weather,
    "progressed": progressed,
  }
  # Green / junction go scenes should not be scored as "did not stop".
  if scene.must_go and not scene.must_stop:
    metrics["must_stop"] = False
    if not progressed and plant.state.v < 1.0:
      metrics["stopped_forever"] = True
  return score_run(metrics)


def run_suite() -> dict:
  results = [run_scene(sc) for sc in build_scenes()]
  passed = sum(1 for r in results if r["status"] == "PASS")
  summary = {
    "suite": "traffic-control-non-holdout",
    "n": len(results),
    "passed": passed,
    "failed": len(results) - passed,
    "collisions": sum(int(r["collisions"]) for r in results),
    "red_light_runs": sum(int(r["red_light_runs"]) for r in results),
    "stop_sign_runs": sum(int(r["stop_sign_runs"]) for r in results),
    "harsh_brakes": sum(int(r["harsh_brakes"]) for r in results),
    "results": results,
  }
  return summary


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--json", default="")
  args = parser.parse_args()
  summary = run_suite()
  print(f"traffic-control suite: {summary['passed']}/{summary['n']} PASS")
  print(
    f"collisions={summary['collisions']} red_light_runs={summary['red_light_runs']} "
    f"stop_sign_runs={summary['stop_sign_runs']} harsh_brakes={summary['harsh_brakes']}"
  )
  for row in summary["results"]:
    if row["status"] != "PASS":
      print(f"  FAIL {row['scenario']}: {row['notes']} s={row['final_s']} v={row['final_v']} "
            f"harsh={row['harsh_brakes']} min_a={row['min_accel_mps2']} jerk={row['peak_jerk_mps3']}")
  if args.json:
    Path(args.json).write_text(json.dumps(summary, indent=2))
  return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
  raise SystemExit(main())
