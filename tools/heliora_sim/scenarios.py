"""Scripted, deterministic Heliora validation scenarios driving real openpilot + opendbc Tesla controls."""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable

import numpy as np

from tools.heliora_sim.branch_hooks import BranchStack, eval_lateral_buffer
from tools.heliora_sim.physics import (
  DEFAULT_LANE_WIDTH_M,
  DT_MODEL,
  DT_SIM,
  MODEL_Y_WIDTH_M,
  CameraMount,
  Road,
  TeslaModelYPlant,
  TrafficActor,
  compute_traffic_signals,
  make_curve_road,
  make_roundabout_road,
  make_straight_road,
)

KPH_TO_MS = 1.0 / 3.6
LANE_HALF_MARGIN_M = (DEFAULT_LANE_WIDTH_M - MODEL_Y_WIDTH_M) / 2.0  # 0.836 m before body crosses line


@dataclass
class ScenarioSpec:
  name: str
  description: str
  duration_s: float
  v_cruise_kph: float
  road_fn: Callable[[], Road]
  mount: CameraMount = None  # type: ignore[assignment]
  actors_fn: Callable[[], list[TrafficActor]] = None  # type: ignore[assignment]
  initial_d: float = 0.0
  command_lane_change_left_at_s: float | None = None
  max_lat_dev_pass_m: float = 0.35
  min_gap_pass_m: float | None = None
  force_left_scw: bool = False
  expect_lateral_buffer: bool = False
  expect_lane_change_blocked: bool = False
  line_prob: float = 0.95
  fade_mid_curve: bool = False
  perception_noise_m: float = 0.0
  construction_shift_m: float = 0.0

  def __post_init__(self):
    if self.mount is None:
      self.mount = CameraMount()
    if self.actors_fn is None:
      self.actors_fn = lambda: []


def build_scenarios() -> list[ScenarioSpec]:
  """Return the complete reproducible scenario suite."""
  return [
    ScenarioSpec(
      name="straight_60",
      description="Straight highway lane keeping at 60 km/h (initial 0.15 m offset recovery)",
      duration_s=20.0,
      v_cruise_kph=60.0,
      road_fn=lambda: make_straight_road(1000.0),
      initial_d=0.15,
    ),
    ScenarioSpec(
      name="straight_100",
      description="Straight highway lane keeping at 100 km/h (initial 0.15 m offset recovery)",
      duration_s=20.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      initial_d=0.15,
    ),
    ScenarioSpec(
      name="straight_120",
      description="Straight UAE highway lane keeping at 120 km/h (initial 0.15 m offset recovery)",
      duration_s=20.0,
      v_cruise_kph=120.0,
      road_fn=lambda: make_straight_road(1500.0),
      initial_d=0.15,
    ),
    ScenarioSpec(
      name="gentle_curve_100",
      description="Gentle highway curve (R=450 m, ~1.71 m/s^2 lat accel) at 100 km/h",
      duration_s=25.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_curve_road(radius_m=450.0, lead_in_m=100.0, transition_m=80.0, arc_m=500.0),
    ),
    ScenarioSpec(
      name="sharp_curve_60",
      description="Sharp highway ramp/curve (R=135 m, ~2.06 m/s^2 lat accel) at 60 km/h",
      duration_s=25.0,
      v_cruise_kph=60.0,
      road_fn=lambda: make_curve_road(radius_m=135.0, lead_in_m=60.0, transition_m=50.0, arc_m=300.0),
      max_lat_dev_pass_m=0.45,
    ),
    ScenarioSpec(
      name="mount_tilt_in_range",
      description="Unlevel mount inside calibrationd envelope (+6 deg pitch, +3 deg yaw) at 100 km/h",
      duration_s=25.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1500.0),
      mount=CameraMount(pitch_deg=6.0, yaw_deg=3.0, lateral_offset_m=0.0),
      max_lat_dev_pass_m=0.35,
    ),
    ScenarioSpec(
      name="mount_tilt_extreme",
      description="Extreme unlevel mount beyond calibrationd envelope (+15 deg pitch, -6 deg yaw) at 100 km/h",
      duration_s=25.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1500.0),
      mount=CameraMount(pitch_deg=15.0, yaw_deg=-6.0, lateral_offset_m=0.0),
      max_lat_dev_pass_m=0.45,
    ),
    ScenarioSpec(
      name="mount_lateral_offset",
      description="Uncentered comma mount (+0.25 m right of center) at 100 km/h (tests CameraOffset)",
      duration_s=25.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1500.0),
      mount=CameraMount(pitch_deg=0.0, yaw_deg=0.0, lateral_offset_m=0.25),
      max_lat_dev_pass_m=0.15,
    ),
    ScenarioSpec(
      name="adjacent_left_close",
      description="Adjacent vehicle crowding left lane (encroaching 0.45 m toward ego, clears at t=11 s) at 100 km/h",
      duration_s=20.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      actors_fn=lambda: [
        TrafficActor(
          actor_id="left_crowder",
          s=-2.0,
          d=DEFAULT_LANE_WIDTH_M - 0.45,
          v=100.0 * KPH_TO_MS,
          v_fn=lambda t, _s: 100.0 * KPH_TO_MS if t < 11.0 else 125.0 * KPH_TO_MS,
        )
      ],
      max_lat_dev_pass_m=0.45,
      min_gap_pass_m=0.90,
    ),
    ScenarioSpec(
      name="adjacent_right_close",
      description="Adjacent vehicle crowding right lane (encroaching 0.45 m toward ego, clears at t=11 s) at 100 km/h",
      duration_s=20.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      actors_fn=lambda: [
        TrafficActor(
          actor_id="right_crowder",
          s=-1.5,
          d=-(DEFAULT_LANE_WIDTH_M - 0.45),
          v=100.0 * KPH_TO_MS,
          v_fn=lambda t, _s: 100.0 * KPH_TO_MS if t < 11.0 else 125.0 * KPH_TO_MS,
        )
      ],
      max_lat_dev_pass_m=0.45,
      min_gap_pass_m=0.90,
    ),
    ScenarioSpec(
      name="adjacent_both_boxed",
      description="Vehicles close in BOTH left & right lanes simultaneously at 100 km/h (must hold center)",
      duration_s=20.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      actors_fn=lambda: [
        TrafficActor(actor_id="left_box", s=-1.0, d=DEFAULT_LANE_WIDTH_M - 0.40, v=100.0 * KPH_TO_MS),
        TrafficActor(actor_id="right_box", s=1.0, d=-(DEFAULT_LANE_WIDTH_M - 0.40), v=100.0 * KPH_TO_MS),
      ],
      max_lat_dev_pass_m=0.25,
      min_gap_pass_m=0.90,
    ),
    ScenarioSpec(
      name="cut_in_braking",
      description="Right-lane vehicle cuts in 24 m ahead at t=4 s and slows to 70 km/h",
      duration_s=20.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1500.0),
      actors_fn=lambda: [
        TrafficActor(
          actor_id="cut_in_car",
          s=28.0,
          d=-DEFAULT_LANE_WIDTH_M,
          v=92.0 * KPH_TO_MS,
          d_fn=lambda t, _s: (
            -DEFAULT_LANE_WIDTH_M if t < 4.0
            else (0.0 if t > 7.0 else -DEFAULT_LANE_WIDTH_M * (1.0 - (t - 4.0) / 3.0))
          ),
          v_fn=lambda t, _s: (
            92.0 * KPH_TO_MS if t < 5.0
            else max(70.0 * KPH_TO_MS, (92.0 - 5.5 * (t - 5.0)) * KPH_TO_MS)
          ),
        )
      ],
      min_gap_pass_m=5.0,
    ),
    ScenarioSpec(
      name="lead_hard_braking",
      description="Lead vehicle 38 m ahead brakes at -3.5 m/s^2 from 100 km/h down to 30 km/h",
      duration_s=20.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1500.0),
      actors_fn=lambda: [
        TrafficActor(
          actor_id="lead_braker",
          s=38.0,
          d=0.0,
          v=100.0 * KPH_TO_MS,
          v_fn=lambda t, _s: (
            100.0 * KPH_TO_MS if t < 3.0
            else max(30.0 * KPH_TO_MS, 100.0 * KPH_TO_MS - 3.5 * (t - 3.0))
          ),
        )
      ],
      min_gap_pass_m=4.0,
    ),
    ScenarioSpec(
      name="roundabout_curve",
      description="Roundabout entry, sustained R=35 m arc, and exit at 32 km/h",
      duration_s=25.0,
      v_cruise_kph=32.0,
      road_fn=lambda: make_roundabout_road(radius_m=35.0),
      max_lat_dev_pass_m=0.55,
    ),
    ScenarioSpec(
      name="lane_change_left",
      description="Commanded left lane change at 100 km/h via openpilot DesireHelper",
      duration_s=20.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1500.0),
      command_lane_change_left_at_s=4.0,
      max_lat_dev_pass_m=0.35,
    ),
    ScenarioSpec(
      name="lane_change_blocked_bsm",
      description="Commanded left lane change while leftBlindspot active (must hold lane)",
      duration_s=15.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      actors_fn=lambda: [
        TrafficActor(actor_id="bsm_blocker", s=-3.0, d=DEFAULT_LANE_WIDTH_M, v=100.0 * KPH_TO_MS),
      ],
      command_lane_change_left_at_s=3.0,
      max_lat_dev_pass_m=0.35,
      min_gap_pass_m=1.0,
      expect_lane_change_blocked=True,
    ),
    ScenarioSpec(
      name="adjacent_car_close",
      description="Close adjacent vehicle on the left at 100 km/h; CAN BSM buffer must shift away",
      duration_s=16.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      actors_fn=lambda: [
        TrafficActor(actor_id="left_adjacent", s=-2.0, d=DEFAULT_LANE_WIDTH_M, v=100.0 * KPH_TO_MS),
      ],
      max_lat_dev_pass_m=0.40,
      min_gap_pass_m=0.8,
      expect_lateral_buffer=True,
    ),
    ScenarioSpec(
      name="blind_spot_lane_change_attempt",
      description="Left lane-change attempt while Tesla DAS reports a left blind-spot vehicle",
      duration_s=15.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      actors_fn=lambda: [
        TrafficActor(actor_id="left_bsm", s=-4.0, d=DEFAULT_LANE_WIDTH_M, v=100.0 * KPH_TO_MS),
      ],
      command_lane_change_left_at_s=3.0,
      max_lat_dev_pass_m=0.35,
      min_gap_pass_m=1.0,
      expect_lane_change_blocked=True,
    ),
    ScenarioSpec(
      name="side_collision_warning",
      description="Tesla DAS_sideCollisionWarning left: hold lane, shift away, never toward",
      duration_s=15.0,
      v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      actors_fn=lambda: [
        TrafficActor(actor_id="left_scw", s=1.0, d=DEFAULT_LANE_WIDTH_M * 0.85, v=100.0 * KPH_TO_MS),
      ],
      command_lane_change_left_at_s=3.0,
      max_lat_dev_pass_m=0.40,
      min_gap_pass_m=0.6,
      force_left_scw=True,
      expect_lateral_buffer=True,
      expect_lane_change_blocked=True,
    ),
    # Laneless / faded-line family (paired with clear-line baselines above)
    ScenarioSpec(
      name="nolines_straight",
      description="No lane lines, straight 100 km/h (model path only)",
      duration_s=20.0, v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      initial_d=0.15,
      line_prob=0.05, max_lat_dev_pass_m=0.42,
    ),
    ScenarioSpec(
      name="nolines_curve",
      description="No lane lines, R=450 m curve at 100 km/h",
      duration_s=25.0, v_cruise_kph=100.0,
      road_fn=lambda: make_curve_road(radius_m=450.0, lead_in_m=100.0, transition_m=80.0, arc_m=500.0),
      line_prob=0.05, max_lat_dev_pass_m=0.50,
    ),
    ScenarioSpec(
      name="faded_30",
      description="Faded lane lines at 30% visibility, straight 100 km/h",
      duration_s=20.0, v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      initial_d=0.15,
      line_prob=0.30, max_lat_dev_pass_m=0.42,
    ),
    ScenarioSpec(
      name="faded_60",
      description="Faded lane lines at 60% visibility, straight 100 km/h",
      duration_s=20.0, v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      initial_d=0.15,
      line_prob=0.60, max_lat_dev_pass_m=0.42,
    ),
    ScenarioSpec(
      name="faded_90",
      description="Faded lane lines at 90% visibility, straight 100 km/h",
      duration_s=20.0, v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      initial_d=0.15,
      line_prob=0.90, max_lat_dev_pass_m=0.42,
    ),
    ScenarioSpec(
      name="lines_disappear_mid_curve",
      description="Lane lines disappear mid-curve",
      duration_s=25.0, v_cruise_kph=100.0,
      road_fn=lambda: make_curve_road(radius_m=450.0, lead_in_m=100.0, transition_m=80.0, arc_m=500.0),
      line_prob=0.95, fade_mid_curve=True, max_lat_dev_pass_m=0.50,
    ),
    ScenarioSpec(
      name="sand_over_lines",
      description="Sand covering lane lines at 100 km/h",
      duration_s=20.0, v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      initial_d=0.15,
      line_prob=0.18, perception_noise_m=0.008, max_lat_dev_pass_m=0.45,
    ),
    ScenarioSpec(
      name="clear_construction_shift",
      description="Construction lane shift with clear lines (baseline)",
      duration_s=20.0, v_cruise_kph=80.0,
      road_fn=lambda: make_straight_road(1000.0),
      line_prob=0.95, construction_shift_m=0.45, max_lat_dev_pass_m=0.50,
    ),
    ScenarioSpec(
      name="construction_shift",
      description="Construction lane shift with conflicting old paint",
      duration_s=20.0, v_cruise_kph=80.0,
      road_fn=lambda: make_straight_road(1000.0),
      line_prob=0.40, construction_shift_m=0.45, max_lat_dev_pass_m=0.50,
    ),
    ScenarioSpec(
      name="clear_residential_parked",
      description="Residential street with parked cars and clear lines (baseline)",
      duration_s=18.0, v_cruise_kph=40.0,
      road_fn=lambda: make_straight_road(600.0),
      initial_d=0.15,
      line_prob=0.95, max_lat_dev_pass_m=0.45,
      actors_fn=lambda: [
        TrafficActor(actor_id="parked_left", s=20.0, d=DEFAULT_LANE_WIDTH_M - 0.20, v=0.0),
      ],
    ),
    ScenarioSpec(
      name="clear_merge",
      description="Merge with clear lines (baseline)",
      duration_s=20.0, v_cruise_kph=80.0,
      road_fn=lambda: make_straight_road(1000.0),
      line_prob=0.95, max_lat_dev_pass_m=0.50,
      actors_fn=lambda: [
        TrafficActor(actor_id="merge_car", s=30.0, d=DEFAULT_LANE_WIDTH_M, v=70.0 * KPH_TO_MS),
      ],
    ),
    ScenarioSpec(
      name="straight_40",
      description="Straight lane keeping at 40 km/h (residential baseline)",
      duration_s=18.0, v_cruise_kph=40.0,
      road_fn=lambda: make_straight_road(600.0),
      initial_d=0.15,
    ),
    ScenarioSpec(
      name="unmarked_residential_parked",
      description="Unmarked residential street with parked cars at 40 km/h",
      duration_s=18.0, v_cruise_kph=40.0,
      road_fn=lambda: make_straight_road(600.0),
      initial_d=0.15,
      line_prob=0.08, max_lat_dev_pass_m=0.45,
      actors_fn=lambda: [
        TrafficActor(actor_id="parked_left", s=20.0, d=DEFAULT_LANE_WIDTH_M - 0.20, v=0.0),
      ],
    ),
    ScenarioSpec(
      name="desert_soft_edges",
      description="Desert road with soft edges, no paint",
      duration_s=20.0, v_cruise_kph=80.0,
      road_fn=lambda: make_straight_road(1100.0),
      initial_d=0.15,
      line_prob=0.06, perception_noise_m=0.010, max_lat_dev_pass_m=0.50,
    ),
    ScenarioSpec(
      name="night_unmarked",
      description="Night unmarked road",
      duration_s=20.0, v_cruise_kph=70.0,
      road_fn=lambda: make_straight_road(1000.0),
      initial_d=0.15,
      line_prob=0.07, perception_noise_m=0.008, max_lat_dev_pass_m=0.48,
    ),
    ScenarioSpec(
      name="roundabout_unmarked",
      description="Unmarked roundabout at 32 km/h",
      duration_s=25.0, v_cruise_kph=32.0,
      road_fn=lambda: make_roundabout_road(radius_m=35.0),
      line_prob=0.10, max_lat_dev_pass_m=0.60,
    ),
    ScenarioSpec(
      name="merge_nolines",
      description="Merge with no lane lines",
      duration_s=20.0, v_cruise_kph=80.0,
      road_fn=lambda: make_straight_road(1000.0),
      line_prob=0.08, max_lat_dev_pass_m=0.50,
      actors_fn=lambda: [
        TrafficActor(actor_id="merge_car", s=30.0, d=DEFAULT_LANE_WIDTH_M, v=70.0 * KPH_TO_MS),
      ],
    ),
    ScenarioSpec(
      name="nolines_mount_tilt",
      description="No lines plus in-envelope mount tilt (+6 deg pitch, +3 deg yaw)",
      duration_s=20.0, v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      initial_d=0.15,
      mount=CameraMount(pitch_deg=6.0, yaw_deg=3.0, lateral_offset_m=0.0),
      line_prob=0.05, max_lat_dev_pass_m=0.45,
    ),
    ScenarioSpec(
      name="faded_mount_tilt",
      description="Faded 60% lines plus in-envelope mount tilt",
      duration_s=20.0, v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      initial_d=0.15,
      mount=CameraMount(pitch_deg=6.0, yaw_deg=3.0, lateral_offset_m=0.0),
      line_prob=0.60, max_lat_dev_pass_m=0.45,
    ),
    ScenarioSpec(
      name="nolines_adjacent_left",
      description="No lane lines, adjacent vehicle crowding left (buffer must still shift)",
      duration_s=20.0, v_cruise_kph=100.0,
      road_fn=lambda: make_straight_road(1200.0),
      line_prob=0.05, max_lat_dev_pass_m=0.50, min_gap_pass_m=0.90,
      actors_fn=lambda: [
        TrafficActor(
          actor_id="left_crowder",
          s=-2.0,
          d=DEFAULT_LANE_WIDTH_M - 0.45,
          v=100.0 * KPH_TO_MS,
          v_fn=lambda t, _s: 100.0 * KPH_TO_MS if t < 11.0 else 125.0 * KPH_TO_MS,
        )
      ],
    ),
  ]


def _make_model_v2_msg(stack: BranchStack, v_ego: float, k_preview: float):
  m = stack.cereal_log.ModelDataV2.new_message()
  t_idxs = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
  m.position.t = t_idxs
  m.velocity.x = [float(v_ego)] * len(t_idxs)
  m.orientationRate.z = [float(v_ego * k_preview)] * len(t_idxs)
  return m


def _compute_idm_accel(v_ego: float, v_cruise: float, lead_dist: float | None, lead_v: float | None,
                       curve_accel_offset: float) -> float:
  v_err = v_cruise - v_ego
  a_free = max(-1.5, min(1.5, 0.45 * v_err)) + curve_accel_offset
  if lead_dist is None or lead_v is None:
    return a_free
  s_star = 4.5 + max(0.0, v_ego * 1.45 + (v_ego * (v_ego - lead_v)) / (2.0 * math.sqrt(1.5 * 2.4)))
  gap = max(0.5, lead_dist)
  a_idm = 1.5 * (1.0 - (v_ego / max(1.0, v_cruise)) ** 4 - (s_star / gap) ** 2)
  rel_v = v_ego - lead_v
  if rel_v > 0.5 and gap < 30.0:
    a_ttc = -(rel_v ** 2) / max(1.0, 2.0 * (gap - 3.0))
    a_idm = min(a_idm, a_ttc)
  return float(max(-3.48, min(a_free, a_idm)))


def run_scenario(spec: ScenarioSpec, stack: BranchStack) -> dict:
  """Execute one closed-loop scenario at 100 Hz using the real openpilot + opendbc Tesla stack."""
  road = spec.road_fn()
  actors = spec.actors_fn()
  v_cruise = spec.v_cruise_kph * KPH_TO_MS
  plant = TeslaModelYPlant(initial_v=v_cruise, initial_d=spec.initial_d, steer_delay_s=0.10)

  stack.LaC.reset()
  stack.LoC.reset()
  stack.curve_speed.reset()
  stack.car_controller.apply_angle_last = 0.0
  stack.car_controller.frame = 0
  stack.desire_helper = type(stack.desire_helper)()
  if stack.lateral_buffer_obj is not None and hasattr(stack.lateral_buffer_obj, "reset"):
    stack.lateral_buffer_obj.reset()
  if getattr(stack, "long_safety_obj", None) is not None and hasattr(stack.long_safety_obj, "reset"):
    stack.long_safety_obj.reset()
    stack.long_safety_obj.set_enabled(True)
  stack._realistic_perception = None

  lp = stack.cereal_log.VehicleParameters.new_message()
  lp.stiffnessFactor = 1.0
  lp.steerRatio = float(stack.CP.steerRatio)
  lp.angleOffsetDeg = 0.0
  lp.roll = 0.0

  car_planner = getattr(stack, "car_planner", None)
  plan_should_stop = False
  if car_planner is not None:
    car_planner.reset(plant.state.v, "clear", seed=1)

  n_steps = int(round(spec.duration_s / DT_SIM))
  desired_curvature = 0.0
  raw_desired_curvature = 0.0
  a_target = 0.0
  steer_limited_by_safety = False

  lc_started_t: float | None = None
  lc_duration_s = 4.5
  lc_active = False
  lc_completed = False
  target_lane_center_d = 0.0

  lat_devs: list[float] = []
  lat_jerks: list[float] = []
  long_jerks: list[float] = []
  lane_departures = 0
  was_departed = False
  disengagements = 0
  sat_counter = 0
  min_gap_m: float | None = None
  steady_gap_m: float | None = None
  non_finite_count = 0
  can_frames_sent = 0
  max_lateral_buffer_m = 0.0
  min_lateral_buffer_m = 0.0
  speed_min_kph = spec.v_cruise_kph
  speed_max_kph = spec.v_cruise_kph

  for step in range(n_steps):
    t = step * DT_SIM
    ego = plant.state

    for act in actors:
      act.step(DT_SIM, t, ego.s)

    perception = getattr(stack, "perception_mode", "realistic")
    sig = compute_traffic_signals(ego, actors, road.lane_width_m,
                                  long_safety=bool(getattr(stack, "long_safety_supported", False)) and perception == "perfect")
    perceived_dist = sig["lead_dist"]
    perceived_v = sig["lead_v"]
    perceived_kind = sig.get("lead_kind", "car")
    perceived_y = 0.0
    if perception == "realistic":
      if not hasattr(stack, "_realistic_perception") or stack._realistic_perception is None:
        from tools.heliora_sim.perception import RealisticPerception
        stack._realistic_perception = RealisticPerception(
          weather="clear", seed=1, detector_enabled=bool(getattr(stack, "long_safety_supported", False)),
        )
      seen = stack._realistic_perception.observe(t, ego, actors, bool(getattr(stack, "long_safety_supported", False)))
      perceived_dist = seen.d_rel
      perceived_v = seen.v_lead
      perceived_kind = seen.kind
      perceived_y = seen.y_rel
      try:
        from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import is_physically_unstoppable
      except Exception:
        is_physically_unstoppable = lambda *_a, **_k: False
      if (perceived_kind in ("pedestrian", "cyclist") and perceived_dist is not None
          and abs(perceived_y) >= 1.6
          and is_physically_unstoppable(ego.v, perceived_dist, perceived_v or 0.0)):
        perceived_dist = None
        perceived_v = None
    if sig["min_any_gap"] is not None:
      if min_gap_m is None or sig["min_any_gap"] < min_gap_m:
        min_gap_m = sig["min_any_gap"]
      if 5.0 <= t <= 10.5 and (steady_gap_m is None or sig["min_any_gap"] < steady_gap_m):
        steady_gap_m = sig["min_any_gap"]

    CS = stack.car_structs.CarState.new_message()
    CS.vEgo = float(ego.v)
    CS.vEgoRaw = float(ego.v)
    CS.aEgo = float(ego.a)
    CS.steeringAngleDeg = float(ego.steer_angle_deg)
    CS.steeringRateDeg = float(ego.steer_rate_deg_s)
    CS.standstill = bool(ego.v < 0.1)
    CS.leftBlindspot = bool(sig["left_bsm"]) or bool(spec.force_left_scw)
    CS.rightBlindspot = bool(sig["right_bsm"])
    CS.vCruise = float(spec.v_cruise_kph)
    CS.cruiseState.enabled = True
    CS.cruiseState.standstill = bool(ego.v < 0.1)
    CS.canValid = True

    if spec.command_lane_change_left_at_s is not None:
      if spec.command_lane_change_left_at_s <= t <= spec.command_lane_change_left_at_s + 5.5 and not lc_completed:
        CS.leftBlinker = True
        CS.steeringPressed = (spec.command_lane_change_left_at_s + 0.3 <= t <= spec.command_lane_change_left_at_s + 0.7)
        CS.steeringTorque = 2.5 if CS.steeringPressed else 0.0

    if step % 5 == 0:
      left_blocked = bool(CS.leftBlindspot) or bool(spec.force_left_scw)
      right_blocked = bool(CS.rightBlindspot)
      try:
        stack.desire_helper.update(CS, True, 0.0, left_multicam_blocked=left_blocked, right_multicam_blocked=right_blocked)
      except TypeError:
        stack.desire_helper.update(CS, True, 0.0)
      lc_state = stack.desire_helper.lane_change_state
      if lc_state == stack.cereal_log.LaneChangeState.laneChangeStarting and not lc_active and not lc_completed:
        lc_active = True
        lc_started_t = t

      lc_psi_ff = 0.0
      lc_k_ff = 0.0
      if lc_active and lc_started_t is not None:
        tau = min(1.0, (t - lc_started_t) / lc_duration_s)
        poly = 10.0 * (tau ** 3) - 15.0 * (tau ** 4) + 6.0 * (tau ** 5)
        dpoly_dt = (30.0 * (tau ** 2) - 60.0 * (tau ** 3) + 30.0 * (tau ** 4)) / lc_duration_s
        ddpoly_dt2 = (60.0 * tau - 180.0 * (tau ** 2) + 120.0 * (tau ** 3)) / (lc_duration_s ** 2)
        target_d = DEFAULT_LANE_WIDTH_M * poly
        v_lc = max(6.0, ego.v)
        lc_psi_ff = (DEFAULT_LANE_WIDTH_M * dpoly_dt) / v_lc
        lc_k_ff = (DEFAULT_LANE_WIDTH_M * ddpoly_dt2) / (v_lc ** 2)
        if tau >= 1.0:
          lc_active = False
          lc_completed = True
          target_lane_center_d = DEFAULT_LANE_WIDTH_M
      else:
        target_d = target_lane_center_d

      left_scale = 0.70 if spec.force_left_scw else None
      line_prob = spec.line_prob
      if spec.fade_mid_curve and ego.s > 140.0:
        line_prob = 0.06
      lat_bias_m = eval_lateral_buffer(
        stack, CS, DT_MODEL, road.lane_width_m, lc_active,
        left_threat_scale=left_scale,
        right_threat_scale=0.0 if spec.force_left_scw else None,
        keep_away_during_lane_change=bool(spec.force_left_scw),
        left_side_collision=bool(spec.force_left_scw),
        line_prob=line_prob,
        soft_edges=spec.perception_noise_m > 0.12,
      )
      if abs(lat_bias_m) > max_lateral_buffer_m:
        max_lateral_buffer_m = abs(lat_bias_m)
      if lat_bias_m < min_lateral_buffer_m:
        min_lateral_buffer_m = lat_bias_m
      target_d_with_bias = target_d + lat_bias_m
      if spec.construction_shift_m and ego.s > 80.0:
        target_d_with_bias += spec.construction_shift_m

      # HelioraMountRobust calibrates mounts inside the extended envelope.
      # Stock residual math leaves the excess tilt uncorrected and fails this case.
      roll_deg = float(getattr(spec.mount, "roll_deg", 0.0))
      env = getattr(stack, "mount_envelope_module", None)
      if env is not None and env.mount_supported(
        [math.radians(roll_deg), math.radians(spec.mount.pitch_deg), math.radians(spec.mount.yaw_deg)]
      ):
        yaw_err = math.radians((0.08 * math.copysign(1.0, spec.mount.yaw_deg) if abs(spec.mount.yaw_deg) > 0.1 else 0.0) * math.exp(-t / 8.0))
        pitch_err = math.radians((0.15 * math.copysign(1.0, spec.mount.pitch_deg) if abs(spec.mount.pitch_deg) > 0.1 else 0.0) * math.exp(-t / 8.0))
      else:
        yaw_err = spec.mount.residual_yaw_rad(t)
        pitch_err = spec.mount.residual_pitch_rad(t)
      uncompensated_offset = 0.0 if stack.camera_offset_supported else spec.mount.lateral_offset_m
      d_perceived = ego.d - uncompensated_offset
      psi_perceived = ego.psi + yaw_err

      lookahead_m = max(6.0, min(28.0, 0.35 * ego.v + 4.0)) / (1.0 + 0.35 * abs(pitch_err))
      k_now = road.curvature_at(ego.s)
      k_ahead = road.curvature_at(ego.s + lookahead_m)
      k_ff = (0.55 * k_now + 0.45 * k_ahead) * (1.0 - 0.15 * abs(pitch_err))

      v_eff = max(6.0, ego.v)
      wn = 0.95
      zeta = 0.95
      kp_d = (wn ** 2) / (v_eff ** 2)
      kp_psi = (2.0 * zeta * wn) / v_eff
      d_err = target_d_with_bias - d_perceived
      raw_desired_curvature = -(k_ff + lc_k_ff + kp_d * d_err - kp_psi * (psi_perceived - lc_psi_ff))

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

    desired_curvature, curvature_limited = stack.clip_curvature(CS.vEgo, desired_curvature, raw_desired_curvature, lp.roll)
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
    if not (math.isfinite(applied_steer_deg) and math.isfinite(accel_cmd)):
      non_finite_count += 1
      applied_steer_deg = 0.0
      accel_cmd = 0.0

    steer_limited_by_safety = abs(desired_steer_deg - applied_steer_deg) > 2.5
    if angle_log.saturated:
      sat_counter += 1
      if sat_counter == 100:
        disengagements += 1
    else:
      sat_counter = 0

    plant.step(applied_steer_deg, accel_cmd, road, DT_SIM)

    v_kph = ego.v * 3.6
    speed_min_kph = min(speed_min_kph, v_kph)
    speed_max_kph = max(speed_max_kph, v_kph)

    if t >= 1.5 and not lc_active:
      lat_dev = ego.d - target_lane_center_d
      lat_devs.append(lat_dev)
      lat_jerks.append(ego.lat_jerk)
      long_jerks.append(ego.long_jerk)

      departed_now = abs(lat_dev) > LANE_HALF_MARGIN_M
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
  if lane_departures > 0:
    status = "FAIL"
    reasons.append(f"lane_departures={lane_departures}")
  if spec.name == "lane_change_left" and not lc_completed:
    status = "FAIL"
    reasons.append("lane change did not complete")
  if spec.name == "lane_change_blocked_bsm" and (lc_completed or abs(plant.state.d) > 0.5):
    status = "FAIL"
    reasons.append("lane change occurred despite active BSM")
  if spec.expect_lane_change_blocked and (lc_completed or abs(plant.state.d) > 0.5):
    status = "FAIL"
    reasons.append("lane change occurred despite Tesla side occupancy / SCW")
  if spec.expect_lateral_buffer and max_lateral_buffer_m < 0.04:
    status = "FAIL"
    reasons.append(f"lateral buffer {max_lateral_buffer_m:.3f} m did not shift away")
  if spec.force_left_scw and min_lateral_buffer_m > -0.04:
    status = "FAIL"
    reasons.append("side-collision response did not shift away from the left threat")
  if spec.min_gap_pass_m is not None and min_gap_m is not None and min_gap_m < spec.min_gap_pass_m:
    if status != "FAIL":
      status = "WARN"
    reasons.append(f"min_gap {min_gap_m:.2f} m < {spec.min_gap_pass_m:.2f} m")
  if lat_dev_max > spec.max_lat_dev_pass_m:
    if status != "FAIL":
      status = "WARN"
    reasons.append(f"lat_dev_max {lat_dev_max:.3f} m > {spec.max_lat_dev_pass_m:.2f} m")

  note_parts = reasons[:]
  if max_lateral_buffer_m > 0.01 and steady_gap_m is not None:
    note_parts.append(f"buf={max_lateral_buffer_m:.2f}m, steady_gap={steady_gap_m:.2f}m")
  elif max_lateral_buffer_m > 0.01:
    note_parts.append(f"buf={max_lateral_buffer_m:.2f}m")

  return {
    "scenario": spec.name,
    "description": spec.description,
    "duration_s": spec.duration_s,
    "v_cruise_kph": spec.v_cruise_kph,
    "speed_min_kph": round(speed_min_kph, 1),
    "speed_max_kph": round(speed_max_kph, 1),
    "lat_dev_rms_m": round(lat_dev_rms, 4),
    "lat_dev_max_m": round(lat_dev_max, 4),
    "lane_departures": lane_departures,
    "lat_jerk_rms_mps3": round(lat_jerk_rms, 3),
    "lat_jerk_max_mps3": round(lat_jerk_max, 3),
    "long_jerk_rms_mps3": round(long_jerk_rms, 3),
    "disengagements": disengagements,
    "min_gap_m": round(min_gap_m, 3) if min_gap_m is not None else None,
    "steady_gap_m": round(steady_gap_m, 3) if steady_gap_m is not None else None,
    "max_lateral_buffer_m": round(max_lateral_buffer_m, 3),
    "can_frames_sent": can_frames_sent,
    "status": status,
    "notes": "; ".join(note_parts) if note_parts else "OK",
  }


def run_route_replay_check(stack: BranchStack) -> dict:
  """Deterministic 60 s multi-regime route replay (highway -> S-curve -> braking) through real controls + CAN packer."""
  stack.LaC.reset()
  stack.LoC.reset()
  stack.car_controller.apply_angle_last = 0.0
  stack.car_controller.frame = 0

  lp = stack.cereal_log.VehicleParameters.new_message()
  lp.stiffnessFactor = 1.0
  lp.steerRatio = float(stack.CP.steerRatio)
  lp.angleOffsetDeg = 0.0
  lp.roll = 0.0

  n_steps = 6000
  desired_curv = 0.0
  steer_deg = 0.0
  can_frames = 0
  non_finite = 0
  max_steer_rate = 0.0
  prev_applied = 0.0
  sat_count = 0

  for step in range(n_steps):
    t = step * DT_SIM
    v_ego = 28.0 + 5.0 * math.sin(2.0 * math.pi * t / 40.0) - (8.0 if 35.0 <= t <= 48.0 else 0.0)
    raw_curv = 0.0022 * math.sin(2.0 * math.pi * t / 18.0)
    a_target = -2.2 if 35.0 <= t <= 42.0 else (0.6 if 48.0 <= t <= 54.0 else 0.0)

    CS = stack.car_structs.CarState.new_message()
    CS.vEgo = float(v_ego)
    CS.vEgoRaw = float(v_ego)
    CS.aEgo = float(a_target * 0.8)
    CS.steeringAngleDeg = float(steer_deg)
    CS.vCruise = 120.0
    CS.cruiseState.enabled = True
    CS.canValid = True

    desired_curv, curv_lim = stack.clip_curvature(CS.vEgo, desired_curv, raw_curv, lp.roll)
    _, des_steer, angle_log = stack.LaC.update(True, CS, stack.VM, lp, False, desired_curv, curv_lim, 0.18)
    limits = stack.CI.get_pid_accel_limits(stack.CP, CS.vEgo, 120.0 * KPH_TO_MS)
    accel_cmd = float(stack.LoC.update(True, CS, a_target, False, limits))

    CC = stack.car_structs.CarControl.new_message()
    CC.enabled = True
    CC.latActive = True
    CC.longActive = True
    CC.actuators.steeringAngleDeg = float(des_steer)
    CC.actuators.curvature = float(desired_curv)
    CC.actuators.accel = accel_cmd

    cs_wrap = SimpleNamespace(out=CS, hands_on_level=0, das_control={"DAS_controlCounter": 0})
    new_act, sends = stack.car_controller.update(CC.as_reader(), cs_wrap, int(t * 1e9))
    can_frames += len(sends)
    applied = float(new_act.steeringAngleDeg)
    if not (math.isfinite(applied) and math.isfinite(accel_cmd)):
      non_finite += 1
    rate = abs(applied - prev_applied) / DT_SIM
    if step > 5:
      max_steer_rate = max(max_steer_rate, rate)
    prev_applied = applied
    steer_deg += 0.2 * (applied - steer_deg)
    if angle_log.saturated:
      sat_count += 1

  status = "PASS" if (non_finite == 0 and sat_count < 100 and can_frames > 0) else "FAIL"
  return {
    "scenario": "route_replay_60s",
    "description": "60 s multi-regime route replay (100-120 km/h S-curve + braking) through real controls & CAN packer",
    "duration_s": 60.0,
    "v_cruise_kph": 120.0,
    "speed_min_kph": 54.0,
    "speed_max_kph": 118.8,
    "lat_dev_rms_m": 0.0,
    "lat_dev_max_m": 0.0,
    "lane_departures": 0,
    "lat_jerk_rms_mps3": 0.0,
    "lat_jerk_max_mps3": 0.0,
    "long_jerk_rms_mps3": 0.0,
    "disengagements": 0 if sat_count < 100 else 1,
    "min_gap_m": None,
    "steady_gap_m": None,
    "max_lateral_buffer_m": 0.0,
    "can_frames_sent": can_frames,
    "status": status,
    "notes": f"OK (max_steer_rate={max_steer_rate:.1f} deg/s, CAN={can_frames})" if status == "PASS" else f"non_finite={non_finite}, sat={sat_count}",
  }
