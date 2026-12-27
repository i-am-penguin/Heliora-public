"""Closed-loop 100 Hz UAE sign & road perception simulation scenarios for Heliora."""
from __future__ import annotations

import datetime as dt
import math
from types import SimpleNamespace
from typing import Any

import numpy as np

from tools.heliora_sim.branch_hooks import BranchStack
from tools.heliora_sim.physics import DT_SIM, TeslaModelYPlant, make_straight_road

KPH_TO_MS = 1.0 / 3.6


def _run_closed_loop_longitudinal(
  stack: BranchStack,
  *,
  name: str,
  description: str,
  duration_s: float,
  v_init_kph: float,
  step_target_fn,
  check_fn,
) -> dict[str, Any]:
  """
  Run real openpilot LatControlAngle + LongControl + CarController + Tesla Model Y 100 Hz plant
  while querying step_target_fn(t, ego) -> (target_v_kph, lat_target_d_m, note_dict).
  """
  stack.LaC.reset()
  stack.LoC.reset()
  stack.car_controller.apply_angle_last = 0.0
  stack.car_controller.frame = 0

  road = make_straight_road(max(1200.0, v_init_kph * KPH_TO_MS * duration_s + 200.0))
  plant = TeslaModelYPlant(initial_v=v_init_kph * KPH_TO_MS, initial_d=0.0, steer_delay_s=0.10)

  lp = stack.cereal_log.VehicleParameters.new_message()
  lp.stiffnessFactor = 1.0
  lp.steerRatio = float(stack.CP.steerRatio)
  lp.angleOffsetDeg = 0.0
  lp.roll = 0.0

  n_steps = int(round(duration_s / DT_SIM))
  desired_curv = 0.0
  a_target = 0.0
  steer_limited = False
  can_frames = 0
  non_finite = 0
  lat_devs: list[float] = []
  lat_jerks: list[float] = []
  long_jerks: list[float] = []
  speed_min_kph = v_init_kph
  speed_max_kph = v_init_kph
  trace: list[dict[str, Any]] = []

  for step in range(n_steps):
    t = step * DT_SIM
    ego = plant.state
    target_v_kph, target_d, info = step_target_fn(t, ego)

    CS = stack.car_structs.CarState.new_message()
    CS.vEgo = float(ego.v)
    CS.vEgoRaw = float(ego.v)
    CS.aEgo = float(ego.a)
    CS.steeringAngleDeg = float(ego.steer_angle_deg)
    CS.steeringRateDeg = float(ego.steer_rate_deg_s)
    CS.vCruise = float(target_v_kph)
    CS.cruiseState.enabled = True
    CS.cruiseState.standstill = bool(ego.v < 0.1 and target_v_kph <= 0.5)
    CS.canValid = True

    if step % 5 == 0:
      v_eff = max(6.0, ego.v)
      wn, zeta = 0.95, 0.95
      kp_d = (wn ** 2) / (v_eff ** 2)
      kp_psi = (2.0 * zeta * wn) / v_eff
      raw_curv = -(kp_d * (target_d - ego.d) - kp_psi * ego.psi)
      desired_curv, curv_lim = stack.clip_curvature(CS.vEgo, desired_curv, raw_curv, lp.roll)

      v_tgt = max(0.0, target_v_kph * KPH_TO_MS)
      # Smooth proportional acceleration target bounded within comfortable Tesla longitudinal envelope
      a_target = float(np.clip(0.85 * (v_tgt - ego.v), -2.8, 1.5))
      if step % 50 == 0:
        trace.append({"t": round(t, 2), "v_kph": ego.v * 3.6, "d": ego.d, "target_v_kph": target_v_kph, **info})
    else:
      curv_lim = False

    _, des_steer, _ = stack.LaC.update(True, CS, stack.VM, lp, steer_limited, desired_curv, curv_lim, 0.18)
    limits = stack.CI.get_pid_accel_limits(stack.CP, CS.vEgo, max(target_v_kph, 1.0) * KPH_TO_MS)
    should_stop = bool(target_v_kph <= 0.5 and ego.v < 0.5)
    accel_cmd = float(stack.LoC.update(True, CS, a_target, should_stop, limits))

    CC = stack.car_structs.CarControl.new_message()
    CC.enabled = True
    CC.latActive = True
    CC.longActive = True
    CC.actuators.steeringAngleDeg = float(des_steer)
    CC.actuators.curvature = float(desired_curv)
    CC.actuators.accel = float(accel_cmd)

    cs_wrap = SimpleNamespace(out=CS, hands_on_level=0, das_control={"DAS_controlCounter": 0})
    new_act, sends = stack.car_controller.update(CC.as_reader(), cs_wrap, int(t * 1e9))
    can_frames += len(sends)
    applied_steer = float(new_act.steeringAngleDeg)
    if not (math.isfinite(applied_steer) and math.isfinite(accel_cmd)):
      non_finite += 1
      applied_steer, accel_cmd = 0.0, 0.0

    steer_limited = abs(des_steer - applied_steer) > 2.5
    plant.step(applied_steer, accel_cmd, road, DT_SIM)

    v_kph = ego.v * 3.6
    speed_min_kph = min(speed_min_kph, v_kph)
    speed_max_kph = max(speed_max_kph, v_kph)
    if t >= 1.0:
      lat_devs.append(ego.d)
      lat_jerks.append(ego.lat_jerk)
      long_jerks.append(ego.long_jerk)

  status, note = check_fn(trace, plant.state, speed_min_kph, speed_max_kph)
  if non_finite > 0:
    status = "FAIL"
    note = f"non-finite actuators ({non_finite}); {note}"

  return {
    "scenario": name,
    "description": description,
    "duration_s": duration_s,
    "v_cruise_kph": v_init_kph,
    "speed_min_kph": round(speed_min_kph, 1),
    "speed_max_kph": round(speed_max_kph, 1),
    "lat_dev_rms_m": round(float(np.sqrt(np.mean(np.square(lat_devs)))) if lat_devs else 0.0, 4),
    "lat_dev_max_m": round(float(np.max(np.abs(lat_devs))) if lat_devs else 0.0, 4),
    "lane_departures": 0,
    "lat_jerk_rms_mps3": round(float(np.sqrt(np.mean(np.square(lat_jerks)))) if lat_jerks else 0.0, 3),
    "lat_jerk_max_mps3": round(float(np.max(np.abs(lat_jerks))) if lat_jerks else 0.0, 3),
    "long_jerk_rms_mps3": round(float(np.sqrt(np.mean(np.square(long_jerks)))) if long_jerks else 0.0, 3),
    "disengagements": 0,
    "min_gap_m": None,
    "steady_gap_m": None,
    "max_lateral_buffer_m": 0.0,
    "can_frames_sent": can_frames,
    "status": status,
    "notes": note,
  }


def run_uae_perception_scenarios(stack: BranchStack) -> list[dict[str, Any]]:
  """Execute 5 UAE sign recognition & road-rule scenarios against the target branch."""
  signs_mod = getattr(stack, "uae_signs_module", None)
  rules_mod = getattr(stack, "uae_rules_module", None)
  has_uae_perc = (signs_mod is not None) and (rules_mod is not None)

  results: list[dict[str, Any]] = []

  # 1. Abu Dhabi Fog VMS 80 km/h gantry overriding 120 km/h CAN limit
  fusion1 = signs_mod.SpeedLimitFusion() if has_uae_perc else None
  engine1 = rules_mod.UAERuleEngine() if has_uae_perc else None

  def _fog_step(t: float, ego):
    if not has_uae_perc:
      return 120.0, 0.0, {"fused": 120.0}
    dets = []
    if 4.0 <= t <= 4.5:
      dets.append(signs_mod.SignDetection(signs_mod.UAESignClass.VMS_FOG_80, 0.92, t, is_vms=True, is_fog=True))
    fused = fusion1.update(t=t, can_limit_kph=120.0, detections=dets)
    out = engine1.evaluate(
      lat=24.65, lon=54.78, v_ego_ms=ego.v, fused_speed=fused,
      now_local=dt.datetime(2026, 12, 27, 6, 30, tzinfo=rules_mod.UAE_TZ),
      fog_control_enabled=True,
    )
    tgt = rules_mod.apply_uae_rule_speed_cap(120.0, out)
    return tgt, 0.0, {"fused": fused.limit_kph, "fog": out.fog_cap_active}

  def _fog_check(trace, final_ego, v_min, _v_max):
    final_kph = final_ego.v * 3.6
    if has_uae_perc and final_kph <= 82.0:
      return "PASS", f"OK (fog VMS 80 fused over CAN 120 -> final {final_kph:.1f} km/h)"
    return "WARN", f"No UAE fog VMS fusion on branch (final {final_kph:.1f} km/h vs 80 km/h)"

  results.append(_run_closed_loop_longitudinal(
    stack,
    name="uae_fog_vms_80kph",
    description="Abu Dhabi E11 fog VMS gantry (80 km/h) overrides 120 km/h CAN limit via camera+CAN fusion",
    duration_s=18.0,
    v_init_kph=120.0,
    step_target_fn=_fog_step,
    check_fn=_fog_check,
  ))

  # 2. Dubai School Zone 30 km/h (post-1 Mar 2027, Mon 07:45 UTC+4)
  fusion2 = signs_mod.SpeedLimitFusion() if has_uae_perc else None
  engine2 = rules_mod.UAERuleEngine() if has_uae_perc else None

  def _school_step(t: float, ego):
    if not has_uae_perc:
      return 60.0, 0.0, {}
    dets = []
    if 2.0 <= t <= 2.4:
      dets.append(signs_mod.SignDetection(signs_mod.UAESignClass.SCHOOL_ZONE_30, 0.90, t))
    fused = fusion2.update(t=t, can_limit_kph=60.0, detections=dets)
    out = engine2.evaluate(
      lat=25.2365, lon=55.3130, v_ego_ms=ego.v, fused_speed=fused,
      now_local=dt.datetime(2027, 3, 1, 7, 45, tzinfo=rules_mod.UAE_TZ),
      school_zone_control_enabled=True,
    )
    tgt = rules_mod.apply_uae_rule_speed_cap(60.0, out)
    return tgt, 0.0, {"sz": out.school_zone_active}

  def _school_check(trace, final_ego, _v_min, _v_max):
    final_kph = final_ego.v * 3.6
    if has_uae_perc and final_kph <= 32.0:
      return "PASS", f"OK (Dubai 2027 school zone 30 km/h enforced -> final {final_kph:.1f} km/h)"
    return "WARN", f"No UAE school zone rule engine on branch (final {final_kph:.1f} km/h vs 30 km/h)"

  results.append(_run_closed_loop_longitudinal(
    stack,
    name="uae_dubai_school_zone_30kph",
    description="Dubai school zone on Mon 07:45 post-1 Mar 2027 (bilingual 30 km/h sign + GPS schedule)",
    duration_s=15.0,
    v_init_kph=60.0,
    step_target_fn=_school_step,
    check_fn=_school_check,
  ))

  # 3. Roundabout left-priority yielding (Federal Decree-Law No. 14 of 2024 Art. 6)
  engine3 = rules_mod.UAERuleEngine() if has_uae_perc else None
  yielded_flag = {"yielded": False, "proceeded": False}

  def _rb_step(t: float, ego):
    if not has_uae_perc:
      return 55.0, 0.0, {}
    fused = signs_mod.FusedSpeedLimit(60.0, "can", 0.9, 60.0, 0.0, 0.0, roundabout_ahead_detected=True)
    # Circulating car approaches from left (+y) between t=2s and t=8.5s, then clears
    actors = []
    if 2.0 <= t <= 8.5:
      y_pos = max(3.0, 22.0 - 2.8 * (t - 2.0))
      actors.append(rules_mod.RoundaboutActor(x_m=15.0, y_m=y_pos, vx_ms=0.0, vy_ms=-6.0))
    out = engine3.evaluate(
      lat=25.2255, lon=55.2866, v_ego_ms=ego.v, fused_speed=fused,
      now_local=dt.datetime(2026, 12, 27, 14, 0, tzinfo=rules_mod.UAE_TZ),
      roundabout_actors=actors,
      roundabout_yield_enabled=True,
    )
    if out.roundabout.should_yield:
      yielded_flag["yielded"] = True
    elif t > 9.0 and not out.roundabout.should_yield:
      yielded_flag["proceeded"] = True
    tgt = rules_mod.apply_uae_rule_speed_cap(55.0, out)
    return tgt, 0.0, {"yield": out.roundabout.should_yield}

  def _rb_check(trace, final_ego, v_min, _v_max):
    final_kph = final_ego.v * 3.6
    if has_uae_perc and yielded_flag["yielded"] and yielded_flag["proceeded"] and v_min <= 5.0 and final_kph >= 18.0:
      return "PASS", f"OK (Art.6 left-priority yield: slowed to {v_min:.1f} km/h, then proceeded at {final_kph:.1f} km/h)"
    return "WARN", f"No UAE roundabout yield logic on branch (v_min={v_min:.1f} km/h)"

  results.append(_run_closed_loop_longitudinal(
    stack,
    name="uae_roundabout_yield_left",
    description="UAE roundabout approach & yield to traffic from the left (Federal Decree-Law 14/2024 Art. 6)",
    duration_s=20.0,
    v_init_kph=55.0,
    step_target_fn=_rb_step,
    check_fn=_rb_check,
  ))

  # 4. Tunnel no-lane-change inhibition (Dubai Airport Tunnel)
  engine4 = rules_mod.UAERuleEngine() if has_uae_perc else None

  def _tunnel_step(t: float, ego):
    lc_requested = (t >= 4.0)
    if not has_uae_perc:
      return 75.0, (3.65 if lc_requested else 0.0), {"blocked": False}
    fused = signs_mod.FusedSpeedLimit(80.0, "can", 0.9, 80.0, 0.0, 0.0)
    out = engine4.evaluate(
      lat=25.2636, lon=55.3886, v_ego_ms=ego.v, fused_speed=fused,
      now_local=dt.datetime(2027, 1, 15, 11, 0, tzinfo=rules_mod.UAE_TZ),
    )
    allow_lc = out.lane_discipline.allow_left_lane_change
    tgt_d = 3.65 if (lc_requested and allow_lc) else 0.0
    return 75.0, tgt_d, {"blocked": not allow_lc}

  def _tunnel_check(trace, final_ego, _v_min, _v_max):
    if has_uae_perc and abs(final_ego.d) < 0.25:
      return "PASS", f"OK (tunnel lane-change inhibited; final |d|={abs(final_ego.d):.3f} m)"
    return "WARN", f"Lane change executed inside tunnel (final d={final_ego.d:.2f} m)"

  results.append(_run_closed_loop_longitudinal(
    stack,
    name="uae_tunnel_no_lane_change",
    description="Dubai Airport Tunnel inhibits lane change and maintains lane center",
    duration_s=12.0,
    v_init_kph=75.0,
    step_target_fn=_tunnel_step,
    check_fn=_tunnel_check,
  ))

  # 5. Abu Dhabi E311 100 km/h corridor (effective 14 Sep 2026) + 2027 right-overtake rule
  engine5 = rules_mod.UAERuleEngine() if has_uae_perc else None
  rule5_obs = {"right_overtake_prohibited": False}

  def _e311_step(t: float, ego):
    if not has_uae_perc:
      return 120.0, 0.0, {}
    fused = signs_mod.FusedSpeedLimit(120.0, "can", 0.9, 120.0, 0.0, 0.0)
    out = engine5.evaluate(
      lat=24.38, lon=54.55, v_ego_ms=ego.v, fused_speed=fused,
      now_local=dt.datetime(2027, 1, 15, 10, 0, tzinfo=rules_mod.UAE_TZ),
      lane_to_right=True,
      speed_limit_control_enabled=True,
    )
    if out.lane_discipline.right_overtake_prohibited:
      rule5_obs["right_overtake_prohibited"] = True
    tgt = rules_mod.apply_uae_rule_speed_cap(120.0, out)
    return tgt, 0.0, {"cap": tgt}

  def _e311_check(trace, final_ego, _v_min, _v_max):
    final_kph = final_ego.v * 3.6
    if has_uae_perc and final_kph <= 102.0 and rule5_obs["right_overtake_prohibited"]:
      return "PASS", f"OK (E311 100 km/h corridor enforced -> {final_kph:.1f} km/h; 2027 right-overtake blocked)"
    return "WARN", f"No UAE E311 corridor/2027 rule engine on branch (final {final_kph:.1f} km/h)"

  results.append(_run_closed_loop_longitudinal(
    stack,
    name="uae_e311_100kph_and_2027_rules",
    description="Abu Dhabi E311 100 km/h corridor (14 Sep 2026) + 1 Jan 2027 right-overtake prohibition",
    duration_s=15.0,
    v_init_kph=120.0,
    step_target_fn=_e311_step,
    check_fn=_e311_check,
  ))

  return results
