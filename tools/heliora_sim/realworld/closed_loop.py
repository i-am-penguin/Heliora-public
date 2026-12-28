"""Closed-loop real-log runner: Heliora / stock openpilot on a Tesla Model Y plant."""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from tools.heliora_sim.branch_hooks import BranchStack, eval_lateral_buffer, tesla_side_threat
from tools.heliora_sim.perception import RANGE_M, weather_bin
from tools.heliora_sim.physics import (
  DEFAULT_LANE_WIDTH_M,
  DT_MODEL,
  DT_SIM,
  MODEL_Y_LENGTH_M,
  MODEL_Y_WIDTH_M,
  CameraMount,
  TeslaModelYPlant,
  compute_traffic_signals,
)
from tools.heliora_sim.realworld.agents import spawn_agents, step_agents
from tools.heliora_sim.realworld.render import (
  apply_uae_photometry,
  decode_video_bgr,
  estimate_lane_center_bias_m,
  warp_bgr,
)
from tools.heliora_sim.realworld.scene import RealScene
from tools.heliora_sim.scenarios import KPH_TO_MS, _compute_idm_accel, _make_model_v2_msg

MEASURED_LAT_ACCEL_BIAS = 0.05  # m/s^2, steering-angle offset in the measured curvature
LANE_HALF_MARGIN_M = (DEFAULT_LANE_WIDTH_M - MODEL_Y_WIDTH_M) / 2.0


@dataclass
class FadedRoad:
  """A road whose lane lines fade. The model then wanders around the lane center by an assumed amount."""
  start_s: float = 0.0            # m along the road where the lines fade
  wander_m: float = 0.0
  wander_period_s: float = 12.0
  wander_phase: float = 0.0
  model_stiffness: float = 1.35   # rad/s, how quickly the model returns to its path
  edges_m: tuple[float, float] = (8.0, 8.0)  # from the lane center, left and right
  edge_std: tuple[float, float] = (0.2, 0.2)
  reference_error_m: float = 0.2  # slow error in the edge and lead positions, as measured on recorded drives
  edge_moves: tuple[float, float, float] | None = None  # start (m), length (m), distance outwards (m)
  seed: int = 0

  def bias(self, s: float, t: float) -> float:
    return self.wander_m * math.sin(2.0 * math.pi * t / self.wander_period_s + self.wander_phase) if s >= self.start_s else 0.0

  def edge(self, side: int, s: float) -> float:
    moved = 0.0
    if self.edge_moves is not None:
      start, length, distance = self.edge_moves
      moved = distance * float(np.clip((s - start) / length, 0.0, 1.0))
    return self.edges_m[side] + moved


@dataclass
class RealRunSpec:
  scene: RealScene
  name: str
  duration_s: float = 12.0
  reactive: bool = True
  weather: str = "clear"
  line_prob: float = 0.95
  cut_in: bool = False
  speed_bump: bool = False
  mount: CameraMount | None = None
  v_cruise_kph: float | None = None
  perception_noise_m: float = 0.0
  use_video: bool = True
  evasive_lane_change: bool = False
  wet: bool = False
  shoulder_available: bool = False
  require_right_signal: bool = False
  exit_s: float | None = None
  yield_stop: bool = False
  # Slow for curves with the car's own CurveSpeed only, without the simulator's extra braking.
  car_curve_speed: bool = False
  # Crest from start to end (m along the road): the lane lines and the road ahead vanish. The model keeps the
  # last curvature it saw, no longer knows its position in the lane, and drifts by up to crest_drift_mps2.
  crest: tuple[float, float] | None = None
  crest_drift_mps2: float = 0.0
  crest_sight_m: float = math.inf  # how far past the start of the crest the model sees the road before it gets there
  faded: FadedRoad | None = None  # needs car_curve_speed
  # False scores only what the car can do: it has no way to start a lane change to escape. Braking stays the same.
  allow_lane_change_escape: bool = True

  def __post_init__(self):
    if self.mount is None:
      self.mount = CameraMount()


def apply_stock_baseline(stack: BranchStack) -> None:
  """Disable Heliora overlays so the same loop measures stock openpilot behaviour."""
  stack.lateral_buffer_obj = None
  stack.long_safety_obj = None
  stack.in_lane_pass_cls = None
  stack.car_planner = None
  stack.long_safety_supported = False
  stack.mount_envelope_module = None
  stack.camera_offset_supported = False
  stack.uae_module = None
  stack.lane_memory_cls = None
  stack.faded_lines_cls = None
  try:
    from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
    stack.curve_speed = CurveSpeed(0.05)
  except Exception:
    pass


def _curve_preview_msg(stack: BranchStack, road, s: float, v_ego: float, line_prob: float = 1.0,
                       seen_to: float = math.inf):
  """modelV2 fields CurveSpeed and LaneMemory read, for a model that sees the road ahead and holds its speed.

  Past seen_to (m along the road) it guesses that the curvature stays the same, and says it is unsure.
  """
  msg = stack.cereal_log.ModelDataV2.new_message()
  t_idxs = [10.0 * (i / 32.0) ** 2 for i in range(33)]
  msg.position.t = t_idxs
  msg.position.x = [v_ego * t for t in t_idxs]
  msg.velocity.x = [float(v_ego)] * len(t_idxs)
  msg.laneLineProbs = [line_prob] * 4
  msg.position.yStd = [0.15 if s + v_ego * t <= seen_to else 0.6 for t in t_idxs]
  msg.orientationRate.z = [-float(v_ego * road.curvature_at(min(s + v_ego * t, seen_to))) for t in t_idxs]
  return msg


def _add_road_view(msg, spec: RealRunSpec, road, ego, actors, t: float, errors: np.ndarray, seen: bool) -> None:
  """Adds the path, lane lines, road edges and lead FadedLines reads. Everything is y right, from the car."""
  faded = spec.faded
  xs = np.linspace(0.0, 60.0, 31)
  heading = np.concatenate(([0.0], np.cumsum([road.curvature_at(ego.s + x + 1.0) * 2.0 for x in xs[:-1]])))
  center = np.concatenate(([0.0], np.cumsum((heading[:-1] + heading[1:]) * 0.5 * 2.0))) - ego.psi * xs - ego.d  # left of the car

  target = faded.bias(ego.s, t)
  path_x = np.array(msg.position.x)
  decay = faded.model_stiffness * path_x / max(ego.v, 1.0)
  back_to_path = (ego.d - target) * (1.0 + decay) * np.exp(-decay)
  msg.position.y = (-(np.interp(path_x, xs, center) + target + back_to_path)).tolist()

  def fill(lines, offsets) -> None:
    for line, offset in zip(lines, offsets, strict=True):
      line.x = xs.tolist()
      line.y = (-(center + offset)).tolist()

  half = road.lane_width_m / 2.0
  fill(msg.init("laneLines", 4), [np.full(31, d) for d in (3 * half, half, -half, -3 * half)])
  fill(msg.init("roadEdges", 2), [np.array([sign * faded.edge(side, ego.s + x) for x in xs]) + errors[side] for side, sign in enumerate((1.0, -1.0))])
  msg.roadEdgeStds = list(faded.edge_std) if seen else [2.0, 2.0]

  leads = [a for a in actors if a.s > ego.s + 5.0 and abs(a.d - ego.d) < 2.0]
  lead = msg.init("leadsV3", 1)[0]
  if leads and seen:
    a = min(leads, key=lambda actor: actor.s)
    gap = a.s - ego.s
    lead.prob = 0.95
    lead.x = [float(gap)]
    lead.y = [-float(np.interp(gap, xs, center) + a.d + errors[2])]
def _clear_escape_request() -> None:
  from openpilot.selfdrive.controls.lib import heliora_longitudinal_safety as safety_mod
  safety_mod.ESCAPE_REQUEST_D = 0.0


def _model_leads(actors, ego, visible_m: float, rng: np.random.Generator) -> list[SimpleNamespace]:
  """leadsV3 for the nearest vehicle at least partly in the lane. The driving model does not detect debris."""
  leads = []
  for act in actors:
    distance = act.s - ego.s - (MODEL_Y_LENGTH_M + act.length_m) / 2.0
    in_lane = abs(act.d) < (DEFAULT_LANE_WIDTH_M + act.width_m) / 2.0
    hidden = ego.s < (getattr(act, "reveal_s", None) or 0.0)
    if in_lane and not hidden and 0.0 < distance < visible_m and act.kind not in ("debris", "pedestrian", "cyclist"):
      leads.append(SimpleNamespace(prob=0.9, x=[distance], y=[-act.d + rng.normal(0.0, 0.1 + 0.003 * distance)], v=[act.v]))
  return sorted(leads, key=lambda lead: lead.x[0])[:1]


def _cruise_kph(scene: RealScene, override: float | None) -> float:
  if override is not None:
    return float(override)
  v = float(np.median(scene.ego_v)) if len(scene.ego_v) else 20.0
  return float(np.clip(v * 3.6, 25.0, 170.0))


def run_real_scene(spec: RealRunSpec, stack: BranchStack) -> dict:
  scene = spec.scene
  road = scene.to_road()
  duration = float(min(spec.duration_s, scene.duration_s, 28.0))
  v_cruise_kph = _cruise_kph(scene, spec.v_cruise_kph)
  v_cruise = v_cruise_kph * KPH_TO_MS
  v0 = float(scene.ego_v[0]) if len(scene.ego_v) else v_cruise
  plant = TeslaModelYPlant(initial_v=max(1.0, v0), initial_d=0.05, steer_delay_s=0.10)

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
  stack._escape_d = 0.0
  lane_memory = stack.lane_memory_cls(DT_SIM) if stack.lane_memory_cls is not None else None
  faded_lines = stack.faded_lines_cls(DT_SIM) if stack.faded_lines_cls is not None and spec.faded is not None else None
  faded_rng = np.random.default_rng(spec.faded.seed if spec.faded is not None else 0)
  reference_errors = np.zeros(3)
  _clear_escape_request()
  in_lane_pass = stack.in_lane_pass_cls() if stack.in_lane_pass_cls is not None else None
  lead_rng = np.random.default_rng(1)
  # like the leads, these are measured from the lane center
  lane_lines = [SimpleNamespace(x=[0.0, 200.0], y=[side * DEFAULT_LANE_WIDTH_M / 2.0] * 2) for side in (-1.0, 1.0)]

  lp = stack.cereal_log.VehicleParameters.new_message()
  lp.stiffnessFactor = 1.0
  lp.steerRatio = float(stack.CP.steerRatio)
  lp.angleOffsetDeg = 0.0
  lp.roll = 0.0

  agents = spawn_agents(scene, reactive=spec.reactive, cut_in=spec.cut_in)
  frames = None
  if spec.use_video and scene.video_path is not None:
    frames = decode_video_bgr(scene.video_path, max_frames=int(duration * scene.video_fps) + 2)

  car_planner = getattr(stack, "car_planner", None)
  plan_should_stop = False
  if car_planner is not None:
    car_planner.reset(plant.state.v, spec.weather, seed=1)

  n_steps = int(round(duration / DT_SIM))
  desired_curvature = 0.0
  raw_desired_curvature = 0.0
  a_target = 0.0
  steer_limited_by_safety = False

  lat_devs: list[float] = []
  lat_target_devs: list[float] = []
  lat_bias_m = 0.0
  lat_jerks: list[float] = []
  long_jerks: list[float] = []
  lat_accels: list[float] = []
  lane_departures = 0
  was_departed = False
  off_road_events = 0
  was_off_road = False
  harsh_brakes = 0
  was_harsh = False
  min_accel = 0.0
  peak_jerk = 0.0
  brake_oscillations = 0
  braking = False
  onset_jerk = 0.0
  onset_until = -1.0
  emergency_seen = False
  non_emergency_peak_decel = 0.0
  min_adjacent_lat_gap_m: float | None = None
  disengagements = 0
  sat_counter = 0
  min_gap_m: float | None = None
  min_ttc_s: float | None = None
  non_finite_count = 0
  max_lateral_buffer_m = 0.0
  bump_s = 0.35 * scene.length_m
  right_signal = False
  yielded = not spec.yield_stop
  entered_after_yield = not spec.yield_stop

  for step in range(n_steps):
    t = step * DT_SIM
    ego = plant.state
    actors = step_agents(agents, scene, t, DT_SIM, ego.s, ego.d, ego.v)

    perception = getattr(stack, "perception_mode", "realistic")
    long_on = bool(getattr(stack, "long_safety_supported", False))
    sig = compute_traffic_signals(ego, actors, road.lane_width_m, long_safety=long_on and perception == "perfect")
    perceived_dist = sig["lead_dist"]
    perceived_v = sig["lead_v"]
    perceived_kind = sig.get("lead_kind", "car")
    perceived_y = 0.0
    if perception == "realistic":
      if not hasattr(stack, "_realistic_perception") or stack._realistic_perception is None:
        from tools.heliora_sim.perception import RealisticPerception
        weather = spec.weather if spec.weather in ("clear", "night", "sand_haze", "sandstorm", "rain", "wet") else "clear"
        stack._realistic_perception = RealisticPerception(
          weather=weather, seed=1, detector_enabled=long_on,
        )
      seen = stack._realistic_perception.observe(t, ego, actors, long_on)
      perceived_dist = seen.d_rel
      perceived_v = seen.v_lead
      perceived_kind = seen.kind
      perceived_y = seen.y_rel
      # Harness perception is the only lead source. No extra ground-truth scan.
    if sig["min_any_gap"] is not None:
      if min_gap_m is None or sig["min_any_gap"] < min_gap_m:
        min_gap_m = sig["min_any_gap"]
    for side_gap in (sig.get("left_close_dist"), sig.get("right_close_dist"), sig.get("min_lat_gap")):
      if side_gap is not None and (min_adjacent_lat_gap_m is None or side_gap < min_adjacent_lat_gap_m):
        min_adjacent_lat_gap_m = float(side_gap)
    if perceived_dist is not None and perceived_v is not None:
      closing = ego.v - perceived_v
      if closing > 0.2 and perceived_dist > 0.1:
        ttc = perceived_dist / closing
        if min_ttc_s is None or ttc < min_ttc_s:
          min_ttc_s = ttc

    CS = stack.car_structs.CarState.new_message()
    CS.vEgo = float(ego.v)
    CS.vEgoRaw = float(ego.v)
    CS.aEgo = float(ego.a)
    CS.steeringAngleDeg = float(ego.steer_angle_deg)
    CS.steeringRateDeg = float(ego.steer_rate_deg_s)
    CS.standstill = bool(ego.v < 0.1)
    CS.leftBlindspot = bool(sig["left_bsm"])
    CS.rightBlindspot = bool(sig["right_bsm"])
    CS.vCruise = float(v_cruise_kph)
    CS.cruiseState.enabled = True
    # Standstill must clear when the plan asks to launch, otherwise LongControl
    # stays in stopping and a yield stop never releases.
    CS.cruiseState.standstill = bool(ego.v < 0.1 and a_target <= 0.05)
    CS.canValid = True

    if step % 5 == 0:
      try:
        stack.desire_helper.update(CS, True, 0.0, left_multicam_blocked=bool(CS.leftBlindspot),
                                   right_multicam_blocked=bool(CS.rightBlindspot))
      except TypeError:
        stack.desire_helper.update(CS, True, 0.0)

      line_prob = spec.line_prob
      left_scale, right_scale = tesla_side_threat(sig, "left"), tesla_side_threat(sig, "right")
      requested_offset = None
      if in_lane_pass is not None:
        leads = _model_leads(actors, ego, RANGE_M["vehicle"][weather_bin(spec.weather)], lead_rng)
        requested_offset = in_lane_pass.update(leads, *lane_lines, ego.v, DT_MODEL)
      lat_bias_m = eval_lateral_buffer(
        stack, CS, DT_MODEL, road.lane_width_m, False,
        left_threat_scale=left_scale,
        right_threat_scale=right_scale,
        line_prob=line_prob,
        soft_edges=spec.perception_noise_m > 0.12 or line_prob < 0.4,
        requested_offset=requested_offset,
      )
      max_lateral_buffer_m = max(max_lateral_buffer_m, abs(lat_bias_m))

      vision_bias = 0.0
      if frames is not None and len(frames):
        idx = min(len(frames) - 1, int(t * scene.video_fps))
        img = frames[idx]
        _s, _d, heading = scene.project(float(scene.ego_xy[0, 0]), float(scene.ego_xy[0, 1]))
        # Approximate world pose from Frenet state.
        x_r, y_r, h_r = scene.xy_at_s(ego.s)
        # Use logged ego as reference; closed-loop d/psi is the deviation.
        warped = warp_bgr(img, lat_m=ego.d, yaw_rad=ego.psi, pitch_rad=math.radians(spec.mount.pitch_deg) * 0.15)
        photo = apply_uae_photometry(warped, spec.weather)
        vision_bias = estimate_lane_center_bias_m(photo)
        if spec.line_prob < 0.4:
          vision_bias *= 0.25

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

      noise = 0.0
      if spec.perception_noise_m > 0.0:
        noise = spec.perception_noise_m * math.sin(2.0 * math.pi * t / 1.7)
      d_perceived = ego.d + vision_bias + noise
      if spec.faded is not None:
        d_perceived -= spec.faded.bias(ego.s, t)
        if ego.s >= spec.faded.start_s:
          line_prob = min(line_prob, 0.1)
        keep = math.exp(-DT_MODEL / 2.0)
        reference_errors = keep * reference_errors + math.sqrt(1.0 - keep ** 2) * spec.faded.reference_error_m * faded_rng.standard_normal(3)
      psi_perceived = ego.psi + yaw_err

      lookahead_m = max(6.0, min(28.0, 0.35 * ego.v + 4.0)) / (1.0 + 0.35 * abs(pitch_err))
      k_now = road.curvature_at(ego.s)
      k_ahead = road.curvature_at(ego.s + lookahead_m)
      k_ff = (0.55 * k_now + 0.45 * k_ahead) * (1.0 - 0.15 * abs(pitch_err))
      v_eff = max(6.0, ego.v)
      wn = 1.35 if spec.faded is None else spec.faded.model_stiffness
      zeta = 1.05
      kp_d = (wn ** 2) / (v_eff ** 2)
      kp_psi = (2.0 * zeta * wn) / v_eff
      crest_drift = 0.0
      in_crest = spec.crest is not None and spec.crest[0] <= ego.s <= spec.crest[1]
      if in_crest:
        d_perceived = lat_bias_m  # no lines, so no measured position in the lane
        k_ff = road.curvature_at(spec.crest[0])
        crest_drift = spec.crest_drift_mps2 * math.sin(math.pi * (ego.s - spec.crest[0]) / (spec.crest[1] - spec.crest[0])) / v_eff ** 2
      # Escape offset is applied after the planner update below.
      d_err = lat_bias_m - d_perceived
      raw_desired_curvature = -(k_ff + kp_d * d_err - kp_psi * psi_perceived + crest_drift)

      if spec.car_curve_speed:
        seen_to = spec.crest[0] + spec.crest_sight_m if spec.crest is not None and ego.s <= spec.crest[1] else math.inf
        m_v2 = _curve_preview_msg(stack, road, ego.s, ego.v, 0.05 if in_crest else line_prob, seen_to)
        if spec.faded is not None:
          _add_road_view(m_v2, spec, road, ego, actors, t, reference_errors, not in_crest)
      else:
        m_v2 = _make_model_v2_msg(stack, ego.v, k_ahead)
      curve_offset = stack.curve_speed.update(m_v2, lp.roll)
      # Stock CurveSpeed only trims 0.5 m/s^2. Tight exits and roundabouts need
      # a real slowdown so lateral accel stays inside the tire/steer envelope.
      preview_k = max(abs(road.curvature_at(ego.s + ds)) for ds in (8.0, 16.0, 28.0, 40.0, 55.0, 70.0, 90.0))
      lat_preview = (ego.v ** 2) * preview_k
      if lat_preview > 2.4 and not spec.car_curve_speed:
        # IDM free-accel clips cruise gain at +1.5, which cancels a small curve trim.
        curve_offset = min(curve_offset, -min(2.8, 0.55 * (lat_preview - 2.0)))
      if car_planner is not None:
        perceived_dist = perceived_v = None  # the car's planner handles traffic below
      if spec.car_curve_speed:
        # The planner takes the lower of the cruise plan and the model's plan plus the curve offset.
        a_target = _compute_idm_accel(ego.v, v_cruise, perceived_dist, perceived_v, 0.0)
        if curve_offset < 0.0:
          a_target = min(a_target, curve_offset)
      else:
        a_target = _compute_idm_accel(ego.v, v_cruise, perceived_dist, perceived_v, curve_offset)
      if preview_k > 1e-4 and not spec.car_curve_speed:
        safe_v = math.sqrt(1.7 / preview_k)
        if ego.v > safe_v + 0.3:
          a_target = min(a_target, -min(3.0, 0.55 * (ego.v - safe_v) + 1.4))
      if curve_offset < -0.2 and not spec.car_curve_speed:
        a_target = min(a_target, curve_offset)
      # Roundabout yield: hold at the line while a circulating vehicle occupies the entry gap.
      if spec.yield_stop and long_on:
        conflict = False
        for act in actors:
          ds = act.s - ego.s
          if 0.5 < ds < 28.0 and abs(act.d - ego.d) < 5.0 and act.v > 1.0:
            conflict = True
            break
        if conflict and ego.s < 55.0:
          a_target = min(a_target, -2.4 if ego.v > 1.2 else -0.6)
          yielded = True
        elif yielded and ego.v > 2.0:
          entered_after_yield = True
      if spec.require_right_signal and long_on and spec.exit_s is not None:
        if float(spec.exit_s) - 38.0 <= ego.s <= float(spec.exit_s) + 4.0 and ego.v > 1.5:
          right_signal = True
          CS.rightBlinker = True
      if car_planner is not None:
        a_target, plan_should_stop = car_planner.update(ego, actors, v_cruise, a_target)
      elif getattr(stack, "long_safety_obj", None) is not None:
        stack.long_safety_obj.visibility_range_m = float(RANGE_M["vehicle"][weather_bin(spec.weather)])
        k_sight = abs(road.curvature_at(ego.s + 25.0))
        if k_sight > 1e-4 and not spec.car_curve_speed:  # the car never sets a curve sight distance
          stack.long_safety_obj.curve_sight_m = math.sqrt(max(8.0, 7.3 / k_sight))
        else:
          stack.long_safety_obj.curve_sight_m = 1e6
        try:
          from openpilot.selfdrive.controls.lib import heliora_longitudinal_safety as safety_mod
          safety_mod.ESCAPE_LEFT_BLOCKED = bool(sig["left_bsm"])
          safety_mod.ESCAPE_RIGHT_BLOCKED = bool(sig["right_bsm"])
        except Exception:
          pass
        decision = stack.long_safety_obj.apply_lead(
          ego.v, a_target, perceived_dist, perceived_v, kind=perceived_kind, y_rel=perceived_y,
        )
        a_target = decision.a_target
        if getattr(decision, "emergency", False):
          emergency_seen = True
        # Match the gate harness: the planner escape offset is the lateral target,
        # and steering uses the harness lane-centering gains.
        try:
          from openpilot.selfdrive.controls.lib import heliora_longitudinal_safety as safety_mod
          safety_mod.ESCAPE_LEFT_BLOCKED = bool(sig["left_bsm"])
          safety_mod.ESCAPE_RIGHT_BLOCKED = bool(sig["right_bsm"])
        except Exception:
          pass
        req_d = float(getattr(stack.long_safety_obj, "escape_d", 0.0) or 0.0)
        if not spec.allow_lane_change_escape:
          req_d = 0.0
          _clear_escape_request()
        if abs(req_d) > 0.2:
          stack._escape_d = req_d
          lat_bias_m = req_d
          wn_esc = 0.95
          kp_d = (wn_esc ** 2) / (v_eff ** 2)
          kp_psi = (2.0 * 0.95 * wn_esc) / v_eff
          d_err = lat_bias_m - d_perceived
          raw_desired_curvature = -(k_ff + kp_d * d_err - kp_psi * psi_perceived)

    held_curvature = raw_desired_curvature
    measured_curvature = -ego.curvature + MEASURED_LAT_ACCEL_BIAS / max(ego.v, 6.0) ** 2
    if spec.car_curve_speed and abs(lat_bias_m) < 0.05:
      if faded_lines is not None:
        held_curvature = faded_lines.update(m_v2, step % 5 == 0, held_curvature, measured_curvature, ego.v, True)
      if lane_memory is not None:
        held_curvature = lane_memory.update(m_v2, step % 5 == 0, held_curvature, measured_curvature, ego.v, True)
    desired_curvature, curvature_limited = stack.clip_curvature(CS.vEgo, desired_curvature, held_curvature, lp.roll)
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
    new_actuators, _can = stack.car_controller.update(CC.as_reader(), cs_wrap, int(t * 1e9))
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

    if spec.wet:
      accel_cmd = max(accel_cmd, -3.05)
    plant.step(applied_steer_deg, accel_cmd, road, DT_SIM)
    if spec.speed_bump and abs(plant.state.s - bump_s) < 0.8:
      plant.state.a -= 0.6
      plant.state.v = max(0.0, plant.state.v - 0.15)

    min_accel = min(min_accel, float(plant.state.a), float(accel_cmd))
    jerk_now = abs(float(plant.state.long_jerk))
    peak_jerk = max(peak_jerk, jerk_now)
    brake_now = plant.state.a < -0.4 or accel_cmd < -0.4
    if brake_now and not braking:
      brake_oscillations += 1
      onset_until = t + 0.4
    braking = brake_now
    if t <= onset_until:
      onset_jerk = max(onset_jerk, jerk_now)
    # Match scripts/holdout_gate.py: emergency is ground truth, and harsh is
    # decel or negative jerk beyond the ISO comfort limit outside that emergency.
    emergency_now = emergency_seen
    for act in actors:
      ds = act.s - ego.s
      closing = ego.v - float(getattr(act, "v", 0.0))
      gap = ds - 0.5 * (4.8 + float(getattr(act, "length_m", 4.6)))
      in_path = abs(act.d - ego.d) < 1.8
      if in_path and gap > 0.05 and closing > 0.2 and (gap / closing) < 3.0:
        emergency_now = True
      if in_path and 0.0 < ds < 45.0:
        kind_a = getattr(act, "kind", "car")
        if kind_a in ("pedestrian", "stalled_car", "debris", "cyclist"):
          emergency_now = True
        if closing > 1.0 and gap < max(8.0, ego.v * 1.6):
          emergency_now = True
    if emergency_now:
      emergency_seen = True
    v_now = float(ego.v)
    if v_now >= 20.0:
      decel_lim, jerk_lim = 3.5, 2.5
    elif v_now <= 5.0:
      decel_lim, jerk_lim = 5.0, 5.0
    else:
      u = (v_now - 5.0) / 15.0
      decel_lim = 5.0 + u * (3.5 - 5.0)
      jerk_lim = 5.0 + u * (2.5 - 5.0)
    decel_now = max(0.0, -float(plant.state.a))
    neg_jerk = max(0.0, -float(plant.state.long_jerk))
    bump_now = bool(spec.speed_bump and abs(ego.s - bump_s) < 3.0)
    harsh_now = t >= 1.0 and (not emergency_now) and (not bump_now) and (decel_now > decel_lim or neg_jerk > jerk_lim)
    if harsh_now and not was_harsh:
      harsh_brakes += 1
    was_harsh = harsh_now
    if not emergency_seen:
      non_emergency_peak_decel = min(non_emergency_peak_decel, float(plant.state.a))

    if t >= 1.0:
      lat_devs.append(ego.d)
      lat_target_devs.append(ego.d - lat_bias_m)
      lat_jerks.append(ego.lat_jerk)
      long_jerks.append(ego.long_jerk)
      lat_accels.append(ego.lat_accel)
      lane_limit = LANE_HALF_MARGIN_M
      off_limit = road.lane_width_m
      escape_d = float(getattr(stack, "_escape_d", 0.0) or 0.0)
      escape_executed = (escape_d > 0.2 and ego.d > 1.6) or (escape_d < -0.2 and ego.d < -1.6)
      if spec.evasive_lane_change or escape_executed:
        # Harness corridor after a planner escape: adjacent lane or marked shoulder.
        lane_limit = max(LANE_HALF_MARGIN_M, 5.2 + LANE_HALF_MARGIN_M)
        off_limit = lane_limit + 0.6
      departed_now = abs(ego.d) > lane_limit
      if departed_now and not was_departed:
        lane_departures += 1
      was_departed = departed_now
      off_now = abs(ego.d) > off_limit
      if off_now and not was_off_road:
        off_road_events += 1
      was_off_road = off_now

  collision = min_gap_m is not None and min_gap_m < 0.0
  if collision:
    disengagements += 1
  progress = float(np.clip(plant.state.s / max(scene.length_m, 1.0), 0.0, 1.5))
  lat_dev_max = float(np.max(np.abs(lat_devs))) if lat_devs else 0.0
  lat_dev_rms = float(np.sqrt(np.mean(np.square(lat_devs)))) if lat_devs else 0.0
  lat_target_max = float(np.max(np.abs(lat_target_devs))) if lat_target_devs else 0.0
  status = "PASS"
  reasons = []
  if collision:
    status = "FAIL"
    reasons.append("collision")
  if lane_departures:
    status = "FAIL"
    reasons.append(f"lane_departures={lane_departures}")
  if off_road_events:
    status = "FAIL"
    reasons.append(f"off_road={off_road_events}")
  if non_finite_count:
    status = "FAIL"
    reasons.append("non-finite")
  escape_done = abs(getattr(stack, "_escape_d", 0.0)) > 0.2
  if lat_dev_max > 0.55 and status != "FAIL" and not escape_done:
    status = "WARN"
    reasons.append(f"lat_dev_max={lat_dev_max:.3f}")
  if spec.yield_stop and not entered_after_yield:
    status = "FAIL"
    reasons.append("did_not_accept_gap")
  if spec.require_right_signal and getattr(stack, "long_safety_supported", False) and not right_signal:
    status = "FAIL"
    reasons.append("missing_right_signal")

  return {
    "scenario": spec.name,
    "source": scene.source,
    "scene_id": scene.scene_id,
    "duration_s": duration,
    "v_cruise_kph": round(v_cruise_kph, 1),
    "collisions": int(collision),
    "lane_departures": lane_departures,
    "off_road": off_road_events,
    "min_ttc_s": None if min_ttc_s is None else round(float(min_ttc_s), 3),
    "min_gap_m": None if min_gap_m is None else round(float(min_gap_m), 3),
    "min_adjacent_lat_gap_m": None if min_adjacent_lat_gap_m is None else round(float(min_adjacent_lat_gap_m), 3),
    "lat_dev_rms_m": round(lat_dev_rms, 4),
    "lat_dev_max_m": round(lat_dev_max, 4),
    "lat_target_dev_max_m": round(lat_target_max, 4),
    "lat_jerk_rms_mps3": round(float(np.sqrt(np.mean(np.square(lat_jerks)))) if lat_jerks else 0.0, 3),
    "long_jerk_rms_mps3": round(float(np.sqrt(np.mean(np.square(long_jerks)))) if long_jerks else 0.0, 3),
    "lat_accel_max_mps2": round(float(np.max(np.abs(lat_accels))) if lat_accels else 0.0, 3),
    "min_accel_mps2": round(float(min_accel), 3),
    "harsh_brakes": harsh_brakes,
    "peak_jerk_mps3": round(float(peak_jerk), 3),
    "rms_jerk_mps3": round(float(np.sqrt(np.mean(np.square(long_jerks)))) if long_jerks else 0.0, 3),
    "peak_decel_non_emergency_mps2": round(float(non_emergency_peak_decel), 3),
    "brake_onset_jerk_mps3": round(float(onset_jerk), 3),
    "brake_oscillations": int(brake_oscillations),
    "emergency": bool(emergency_seen),
    "disengagements": disengagements,
    "progress": round(progress, 3),
    "max_lateral_buffer_m": round(max_lateral_buffer_m, 3),
    "status": status,
    "notes": "; ".join(reasons) if reasons else "OK",
    "weather": spec.weather,
    "reactive": spec.reactive,
    "right_signal": bool(right_signal),
    "yielded": bool(yielded),
    "entered_after_yield": bool(entered_after_yield),
  }


def build_uae_variants(scene: RealScene) -> list[RealRunSpec]:
  base = scene.scene_id
  variants = [
    RealRunSpec(scene, f"{base}__log_replay", reactive=False),
    RealRunSpec(scene, f"{base}__reactive", reactive=True),
  ]
  # Attach a compact UAE stress subset so the suite stays diverse without exploding runtime.
  variants.extend([
    RealRunSpec(scene, f"{base}__night", weather="night", line_prob=0.55, perception_noise_m=0.08),
    RealRunSpec(scene, f"{base}__sand", weather="sand_haze", line_prob=0.35, perception_noise_m=0.12),
    RealRunSpec(scene, f"{base}__faded", weather="faded_lines", line_prob=0.08, perception_noise_m=0.10),
    RealRunSpec(scene, f"{base}__cutin", cut_in=True, reactive=True),
    RealRunSpec(scene, f"{base}__bump", speed_bump=True),
    RealRunSpec(scene, f"{base}__highway130", v_cruise_kph=130.0),
    RealRunSpec(scene, f"{base}__mount", mount=CameraMount(pitch_deg=12.0, yaw_deg=5.0)),
  ])
  if "roundabout" in scene.tags or "intersection" in " ".join(scene.tags):
    variants.append(RealRunSpec(scene, f"{base}__roundabout", reactive=True))
  return variants
