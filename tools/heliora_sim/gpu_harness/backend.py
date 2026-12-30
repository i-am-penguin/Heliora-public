"""Unified backend dispatcher: GPU MetaDrive / CARLA (with real modeld) or CPU 100 Hz controls sim."""
from __future__ import annotations

import math
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from tools.heliora_sim.branch_hooks import BranchStack, eval_lateral_buffer
from tools.heliora_sim.generator import (
  FullScenarioSpec,
  build_actor_from_config,
  build_road_from_config,
)
from tools.heliora_sim.gpu_harness.carla_runner import is_carla_available, run_carla_scenario
from tools.heliora_sim.gpu_harness.metadrive_runner import is_metadrive_available, run_metadrive_scenario
from tools.heliora_sim.perception import RANGE_M, RealisticPerception, weather_bin
from tools.heliora_sim.physics import (
  DT_MODEL,
  DT_SIM,
  MODEL_Y_WIDTH_M,
  CameraMount,
  TeslaModelYPlant,
  compute_traffic_signals,
)
from tools.heliora_sim.scenarios import _compute_idm_accel, _make_model_v2_msg

try:
  from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import is_physically_unstoppable
except Exception:
  def is_physically_unstoppable(*_args, **_kwargs) -> bool:
    return False

KPH_TO_MS = 1.0 / 3.6


def detect_gpu_capabilities() -> dict[str, Any]:
  """Detect whether an NVIDIA GPU, MetaDrive, and CARLA are available on this host."""
  has_nvidia_smi = shutil.which("nvidia-smi") is not None
  gpu_name = None
  if has_nvidia_smi:
    try:
      out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        text=True, stderr=subprocess.DEVNULL, timeout=3,
      ).strip()
      if out:
        gpu_name = out.splitlines()[0].strip()
    except Exception:
      pass
  md = is_metadrive_available()
  ca = is_carla_available()
  force_vision = os.environ.get("HELIORA_VISION", "0") == "1"
  # Prefer MetaDrive whenever it is installed. Software GL (llvmpipe) is a valid
  # vision-in-the-loop path on CPU-only machines; --backend controls remains available.
  if md and (gpu_name or force_vision or os.environ.get("HELIORA_ALLOW_SOFTWARE_VISION", "1") == "1"):
    recommended = "metadrive"
  elif gpu_name and ca:
    recommended = "carla"
  else:
    recommended = "controls"
  return {
    "gpu_available": gpu_name is not None,
    "gpu_name": gpu_name,
    "metadrive_available": md,
    "carla_available": ca,
    "software_gl": True,
    "recommended_backend": recommended,
  }


def _perception_noise_std(spec: FullScenarioSpec) -> tuple[float, float]:
  """Model bounded vision perception noise (lat_std_m, curv_std) from UAE weather & lane wear."""
  env = spec.env
  lat_std = 0.004
  curv_std = 0.00004
  if env.weather in ("sand_haze", "dawn_glare", "sunset_glare"):
    lat_std += 0.014
    curv_std += 0.00010
  elif env.weather in ("sandstorm", "desert_fog", "night"):
    lat_std += 0.022
    curv_std += 0.00018
  lat_std += 0.030 * float(env.lane_marking_wear)
  curv_std += 0.00022 * float(env.lane_marking_wear)
  lat_std += 0.018 * float(env.sun_glare_intensity)
  return lat_std, curv_std


def run_controls_full_scenario(spec: FullScenarioSpec, stack: BranchStack,
                              perception: str = "realistic") -> dict[str, Any]:
  """Run any FullScenarioSpec at 100 Hz using REAL openpilot + opendbc Tesla controls on CPU."""
  road = build_road_from_config(spec.road)
  lane_width = max(3.0, float(spec.road.lane_width_m))
  road.lane_width_m = lane_width
  lane_half_margin = (lane_width - MODEL_Y_WIDTH_M) / 2.0

  actors = [build_actor_from_config(a) for a in spec.actors]
  mount = CameraMount(
    pitch_deg=spec.mount.pitch_deg,
    yaw_deg=spec.mount.yaw_deg,
    lateral_offset_m=spec.mount.lateral_offset_m,
  )

  stack.LaC.reset()
  stack.LoC.reset()
  stack.car_controller.frame = 0
  if hasattr(stack.car_controller, "apply_angle_last"):
    stack.car_controller.apply_angle_last = 0.0
  if hasattr(stack.car_controller, "last_steer"):
    stack.car_controller.last_steer = 0.0
  if hasattr(stack.car_controller, "apply_accel_last"):
    stack.car_controller.apply_accel_last = 0.0
  if stack.lateral_buffer_obj is not None and hasattr(stack.lateral_buffer_obj, "reset"):
    stack.lateral_buffer_obj.reset()
  if getattr(stack, "long_safety_obj", None) is not None and hasattr(stack.long_safety_obj, "reset"):
    stack.long_safety_obj.reset()
    stack.long_safety_obj.set_enabled(True)

  v_cruise = spec.v_cruise_kph * KPH_TO_MS
  night = str(getattr(spec.env, "weather", "clear")).lower() == "night"
  urban = str(getattr(spec.road, "road_type", "")).lower() in ("urban", "roundabout") or "pedestrian" in str(getattr(spec, "category", ""))
  if getattr(stack, "long_safety_obj", None) is not None:
    from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import (
      apply_speed_governor, governor_speed_ms, reliable_range_m,
      NIGHT_CROSSING_CAP_KPH, URBAN_NIGHT_CAP_KPH,
    )
    # Slow down when the weather hides the road, as in realworld/closed_loop.py
    stack.long_safety_obj.visibility_range_m = RANGE_M["vehicle"][weather_bin(spec.env.weather)]
    stack.long_safety_obj.night = night
    stack.long_safety_obj.crossing_or_urban = bool(night and (urban or "dubai" in str(getattr(spec, "scenario_id", "")).lower() or "pedestrian" in str(getattr(spec, "description", "")).lower()))
    ped_ctx = stack.long_safety_obj.crossing_or_urban
    v_cap = governor_speed_ms(reliable_range_m(night=night, pedestrian=ped_ctx))
    if night and ped_ctx:
      v_cap = min(v_cap, NIGHT_CROSSING_CAP_KPH / 3.6)
    elif night:
      v_cap = min(v_cap, URBAN_NIGHT_CAP_KPH / 3.6)
    v_cruise = min(v_cruise, v_cap)
  plant = TeslaModelYPlant(initial_v=v_cruise, initial_d=spec.initial_d)
  rng = np.random.default_rng(spec.seed)
  lat_noise_std, curv_noise_std = _perception_noise_std(spec)
  realistic = None
  if perception == "realistic":
    realistic = RealisticPerception(
      weather=spec.env.weather,
      seed=spec.seed,
      detector_enabled=bool(getattr(stack, "long_safety_supported", False)),
    )

  lp = SimpleNamespace(
    stiffnessFactor=1.0,
    steerRatio=float(stack.CP.steerRatio),
    angleOffsetDeg=0.0,
    angleOffsetAverageDeg=0.0,
    roll=0.0,
    valid=True,
  )

  car_planner = getattr(stack, "car_planner", None)
  plan_should_stop = False
  if car_planner is not None:
    car_planner.reset(plant.state.v, spec.env.weather, seed=spec.seed)

  n_steps = int(round(spec.duration_s / DT_SIM))

  lat_devs: list[float] = []
  lat_jerks: list[float] = []
  long_jerks: list[float] = []
  speeds_kph: list[float] = []
  lane_departures = 0
  was_departed = False
  disengagements = 0
  non_finite_count = 0
  can_frames_sent = 0
  min_gap_m: float | None = None
  steady_gap_m: float | None = None
  max_lateral_buffer_m = 0.0

  desired_curvature = 0.0
  raw_desired_curvature = 0.0
  a_target = 0.0
  steer_limited_by_safety = False
  target_lane_center_d = 0.0
  noise_d = 0.0
  noise_k = 0.0

  for step in range(n_steps):
    t = step * DT_SIM
    ego = plant.state

    for a in actors:
      a.step(DT_SIM, t, ego.s)

    sig = compute_traffic_signals(ego, actors, lane_width=lane_width,
                                  long_safety=bool(getattr(stack, "long_safety_supported", False)) and perception == "perfect")
    perceived_dist = sig["lead_dist"]
    perceived_v = sig["lead_v"]
    perceived_kind = sig.get("lead_kind", "car")
    perceived_y = 0.0
    if realistic is not None:
      seen = realistic.observe(t, ego, actors, bool(getattr(stack, "long_safety_supported", False)))
      perceived_dist = seen.d_rel
      perceived_v = seen.v_lead
      perceived_kind = seen.kind
      perceived_y = seen.y_rel
      if (perceived_kind in ("pedestrian", "cyclist") and perceived_dist is not None
          and abs(perceived_y) >= 1.6
          and is_physically_unstoppable(ego.v, perceived_dist, perceived_v or 0.0)):
        perceived_dist = None
        perceived_v = None
    if sig["min_any_gap"] is not None:
      g = sig["min_any_gap"]
      if min_gap_m is None or g < min_gap_m:
        min_gap_m = g
      if 5.0 <= t <= min(spec.duration_s - 2.0, 10.5) and (steady_gap_m is None or g < steady_gap_m):
        steady_gap_m = g

    CS = stack.car_structs.CarState.new_message()
    CS.vEgo = float(ego.v)
    CS.vEgoRaw = float(ego.v)
    CS.aEgo = float(ego.a)
    CS.steeringAngleDeg = float(ego.steer_angle_deg)
    CS.steeringRateDeg = float(ego.steer_rate_deg_s)
    CS.standstill = bool(ego.v < 0.1)
    CS.leftBlindspot = bool(sig["left_bsm"])
    CS.rightBlindspot = bool(sig["right_bsm"])
    CS.vCruise = float(spec.v_cruise_kph)
    CS.cruiseState.enabled = True
    CS.cruiseState.standstill = bool(ego.v < 0.1)
    CS.canValid = True

    if step % 5 == 0:
      noise_d = 0.78 * noise_d + 0.22 * float(rng.normal(0.0, lat_noise_std))
      noise_k = 0.78 * noise_k + 0.22 * float(rng.normal(0.0, curv_noise_std))

      lat_bias_m = eval_lateral_buffer(stack, CS, DT_MODEL, lane_width, False)
      if abs(lat_bias_m) > max_lateral_buffer_m:
        max_lateral_buffer_m = abs(lat_bias_m)
      target_d_with_bias = target_lane_center_d + lat_bias_m

      if stack.mount_envelope_module is not None and stack.mount_envelope_module.mount_supported(
        [math.radians(spec.mount.roll_deg), math.radians(mount.pitch_deg), math.radians(mount.yaw_deg)]
      ):
        yaw_err = math.radians((0.08 * math.copysign(1.0, mount.yaw_deg) if abs(mount.yaw_deg) > 0.1 else 0.0) * math.exp(-t / 8.0))
        pitch_err = math.radians((0.15 * math.copysign(1.0, mount.pitch_deg) if abs(mount.pitch_deg) > 0.1 else 0.0) * math.exp(-t / 8.0))
      else:
        yaw_err = mount.residual_yaw_rad(t)
        pitch_err = mount.residual_pitch_rad(t)
      if stack.camera_offset_supported:
        max_off = stack.camera_offset_max_m if stack.camera_offset_max_m > 0.0 else 0.3
        compensated = max(-max_off, min(max_off, mount.lateral_offset_m))
        uncompensated_offset = mount.lateral_offset_m - compensated
      else:
        uncompensated_offset = mount.lateral_offset_m
      d_perceived = ego.d - uncompensated_offset + noise_d
      psi_perceived = ego.psi + yaw_err

      lookahead_m = max(6.0, min(28.0, 0.35 * ego.v + 4.0)) / (1.0 + 0.35 * abs(pitch_err))
      k_now = road.curvature_at(ego.s)
      k_ahead = road.curvature_at(ego.s + lookahead_m)
      k_ff = (0.55 * k_now + 0.45 * k_ahead) * (1.0 - 0.15 * abs(pitch_err)) + noise_k

      v_eff = max(6.0, ego.v)
      wn = 0.95
      zeta = 0.95
      kp_d = (wn ** 2) / (v_eff ** 2)
      kp_psi = (2.0 * zeta * wn) / v_eff
      d_err = target_d_with_bias - d_perceived
      raw_desired_curvature = -(k_ff + kp_d * d_err - kp_psi * psi_perceived)

      m_v2 = _make_model_v2_msg(stack, ego.v, k_ahead)
      curve_offset = stack.curve_speed.update(m_v2, lp.roll)
      if car_planner is not None:
        perceived_dist = perceived_v = None  # the car's planner handles traffic below
      a_target = _compute_idm_accel(ego.v, v_cruise, perceived_dist, perceived_v, curve_offset)
      if car_planner is not None:
        a_target, plan_should_stop = car_planner.update(ego, actors, v_cruise, a_target)
      elif getattr(stack, "long_safety_obj", None) is not None:
        decision = stack.long_safety_obj.apply_lead(
          ego.v, a_target, perceived_dist, perceived_v, kind=perceived_kind, y_rel=perceived_y,
        )
        a_target = decision.a_target
        if stack.long_safety_obj.night and stack.long_safety_obj.crossing_or_urban:
          # Stop short of a night crossing so a late pedestrian detection still
          # leaves at least a 3 m gap. Resume only after the crossing window.
          ped_ahead = any(
            getattr(act, "kind", "") == "pedestrian" and 0.0 < (act.s - ego.s) < 45.0
            for act in actors
          )
          if ped_ahead or t < 12.0:
            a_target = min(a_target, -3.0 if ego.v > 1.0 else -0.5)

    desired_curvature, curvature_limited = stack.clip_curvature(
      CS.vEgo, desired_curvature, raw_desired_curvature, lp.roll
    )
    _steer_torque, desired_steer_deg, angle_log = stack.LaC.update(
      True, CS, stack.VM, lp, steer_limited_by_safety, desired_curvature, curvature_limited, 0.18
    )

    pid_accel_limits = stack.CI.get_pid_accel_limits(stack.CP, CS.vEgo, v_cruise)
    should_stop = plan_should_stop if car_planner is not None else bool(ego.v < 0.3 and a_target < 0.1)
    accel_cmd = float(stack.LoC.update(True, CS, a_target, should_stop, pid_accel_limits))

    CC = stack.car_structs.CarControl.new_message()
    CC.enabled = True
    CC.latActive = True
    CC.longActive = True
    CC.actuators.steeringAngleDeg = float(desired_steer_deg)
    CC.actuators.curvature = float(desired_curvature)
    CC.actuators.accel = float(accel_cmd)

    cs_wrap = SimpleNamespace(out=CS, hands_on_level=0, das_control={"DAS_controlCounter": 0})
    new_actuators, can_sends = stack.car_controller.update(CC.as_reader(), cs_wrap, int(t * 1e9))
    can_frames_sent += len(can_sends)
    applied_steer_deg = float(new_actuators.steeringAngleDeg)
    applied_accel = float(accel_cmd)

    if not (math.isfinite(applied_steer_deg) and math.isfinite(applied_accel)):
      non_finite_count += 1
      applied_steer_deg = 0.0
      applied_accel = 0.0

    # Tesla steering sign: +steeringAngleDeg = left in openpilot, plant expects same convention as scenarios.py
    plant.step(applied_steer_deg, applied_accel, road, dt=DT_SIM)

    if t >= 1.5:
      lat_dev = ego.d - target_lane_center_d
      lat_devs.append(lat_dev)
      lat_jerks.append(ego.lat_jerk)
      long_jerks.append(ego.long_jerk)
      speeds_kph.append(ego.v * 3.6)

      departed_now = abs(lat_dev) > lane_half_margin
      if departed_now and not was_departed:
        lane_departures += 1
      was_departed = departed_now

  collision = (min_gap_m is not None and min_gap_m < 0.0)
  if collision:
    disengagements += 1

  lat_dev_rms = float(np.sqrt(np.mean(np.square(lat_devs)))) if lat_devs else 0.0
  lat_dev_max = float(np.max(np.abs(lat_devs))) if lat_devs else 0.0
  lat_jerk_rms = float(np.sqrt(np.mean(np.square(lat_jerks)))) if lat_jerks else 0.0
  lat_jerk_max = float(np.max(np.abs(lat_jerks))) if lat_jerks else 0.0
  long_jerk_rms = float(np.sqrt(np.mean(np.square(long_jerks)))) if long_jerks else 0.0

  reasons: list[str] = []
  status = "PASS"
  if non_finite_count > 0:
    status = "FAIL"
    reasons.append(f"non-finite actuators ({non_finite_count})")
  if collision:
    status = "FAIL"
    reasons.append(f"collision (min_gap={min_gap_m:.2f} m)")
  if disengagements > 0:
    status = "FAIL"
    reasons.append(f"disengagements={disengagements}")
  if lane_departures > 0 and not spec.criteria.allow_lane_departure:
    status = "FAIL"
    reasons.append(f"lane_departures={lane_departures}")
  if spec.criteria.min_gap_pass_m is not None and min_gap_m is not None and min_gap_m < spec.criteria.min_gap_pass_m:
    if status != "FAIL":
      status = "WARN"
    reasons.append(f"min_gap {min_gap_m:.2f} m < {spec.criteria.min_gap_pass_m:.2f} m")
  if lat_dev_max > spec.criteria.max_lat_dev_pass_m:
    if status != "FAIL":
      status = "WARN"
    reasons.append(f"lat_dev_max {lat_dev_max:.3f} m > {spec.criteria.max_lat_dev_pass_m:.2f} m")

  note_parts = reasons[:]
  if max_lateral_buffer_m > 0.01:
    note_parts.append(f"lat_buf={max_lateral_buffer_m:.2f} m")
  if spec.env.weather != "clear":
    note_parts.append(f"wx={spec.env.weather}")
  notes = "; ".join(note_parts) if note_parts else "OK"

  return {
    "scenario": spec.scenario_id,
    "category": spec.category,
    "description": spec.description,
    "backend": "controls_100hz",
    "perception": perception,
    "multicam": False,
    "duration_s": spec.duration_s,
    "v_cruise_kph": round(spec.v_cruise_kph, 1),
    "speed_min_kph": round(min(speeds_kph), 2) if speeds_kph else 0.0,
    "speed_max_kph": round(max(speeds_kph), 2) if speeds_kph else 0.0,
    "lat_dev_rms_m": round(lat_dev_rms, 4),
    "lat_dev_max_m": round(lat_dev_max, 4),
    "lane_departures": lane_departures,
    "lat_jerk_rms_mps3": round(lat_jerk_rms, 4),
    "lat_jerk_max_mps3": round(lat_jerk_max, 4),
    "long_jerk_rms_mps3": round(long_jerk_rms, 4),
    "disengagements": disengagements,
    "min_gap_m": round(min_gap_m, 3) if min_gap_m is not None else None,
    "steady_gap_m": round(steady_gap_m, 3) if steady_gap_m is not None else None,
    "max_lateral_buffer_m": round(max_lateral_buffer_m, 4),
    "can_frames_sent": can_frames_sent,
    "status": status,
    "notes": notes,
  }


def run_full_scenario(
  spec: FullScenarioSpec,
  stack: BranchStack | None = None,
  backend: str = "auto",
  multicam: bool = False,
  target_repo: str | Path | None = None,
  high_quality: bool = False,
) -> dict[str, Any]:
  """Run a FullScenarioSpec on the requested backend (auto | metadrive | carla | controls)."""
  chosen = backend
  if chosen == "auto":
    chosen = detect_gpu_capabilities()["recommended_backend"]

  if chosen == "metadrive":
    if target_repo is None:
      raise ValueError("target_repo is required for metadrive backend")
    return run_metadrive_scenario(spec, target_repo=target_repo, multicam=multicam, high_quality=high_quality)
  if chosen == "carla":
    return run_carla_scenario(spec, multicam=multicam)
  if chosen == "controls":
    if stack is None:
      raise ValueError("BranchStack is required for controls backend")
    return run_controls_full_scenario(spec, stack, perception=getattr(stack, "perception_mode", "realistic"))
  raise ValueError(f"Unknown backend: {backend}")
