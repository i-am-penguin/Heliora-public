"""100 Hz Tesla Model Y closed-loop physics, Frenet road geometry, traffic actors, and camera mount model."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

# 2026 Tesla Model Y Juniper AWD physical dimensions
MODEL_Y_WHEELBASE_M = 2.890
MODEL_Y_STEER_RATIO = 12.0
MODEL_Y_WIDTH_M = 1.978          # body width excluding mirrors
MODEL_Y_LENGTH_M = 4.797
DEFAULT_LANE_WIDTH_M = 3.65      # UAE / international highway standard
DT_SIM = 0.01                    # 100 Hz control & physics loop
DT_MODEL = 0.05                  # 20 Hz vision/planner loop

# openpilot calibrationd online correction envelope
CALIB_PITCH_MIN_DEG = -8.0
CALIB_PITCH_MAX_DEG = 13.0
CALIB_YAW_MAX_ABS_DEG = 4.0


@dataclass
class RoadSegment:
  """Piecewise road segment in arc-length s."""
  length_m: float
  curvature_fn: Callable[[float], float]  # local_s -> curvature (1/m), + = left turn, - = right turn


class Road:
  """Multi-segment Frenet road with exact arc-length curvature lookup."""

  def __init__(self, segments: list[RoadSegment], lane_width_m: float = DEFAULT_LANE_WIDTH_M):
    self.segments = segments
    self.lane_width_m = lane_width_m
    self.cum_s: list[float] = [0.0]
    for seg in segments:
      self.cum_s.append(self.cum_s[-1] + seg.length_m)
    self.total_length_m = self.cum_s[-1]

  def curvature_at(self, s: float) -> float:
    if s <= 0.0:
      return self.segments[0].curvature_fn(0.0)
    for i, seg in enumerate(self.segments):
      s0 = self.cum_s[i]
      s1 = self.cum_s[i + 1]
      if s <= s1 or i == len(self.segments) - 1:
        local_s = max(0.0, min(seg.length_m, s - s0))
        return float(seg.curvature_fn(local_s))
    return 0.0


def make_straight_road(length_m: float = 2000.0) -> Road:
  return Road([RoadSegment(length_m, lambda _s: 0.0)])


def make_curve_road(radius_m: float, lead_in_m: float = 120.0, transition_m: float = 60.0,
                    arc_m: float = 500.0, direction: float = 1.0) -> Road:
  k_target = direction / radius_m
  return Road([
    RoadSegment(lead_in_m, lambda _s: 0.0),
    RoadSegment(transition_m, lambda s: k_target * (s / transition_m)),
    RoadSegment(arc_m, lambda _s: k_target),
    RoadSegment(transition_m, lambda s: k_target * (1.0 - s / transition_m)),
    RoadSegment(400.0, lambda _s: 0.0),
  ])


def make_roundabout_road(radius_m: float = 35.0) -> Road:
  """Approach -> right entry curve -> sustained left roundabout arc -> right exit curve -> straight."""
  k_entry = -1.0 / (radius_m * 1.4)
  k_arc = 1.0 / radius_m
  return Road([
    RoadSegment(40.0, lambda _s: 0.0),
    RoadSegment(20.0, lambda s: k_entry * math.sin(math.pi * s / 20.0)),
    RoadSegment(18.0, lambda s: k_arc * (s / 18.0)),
    RoadSegment(110.0, lambda _s: k_arc),
    RoadSegment(18.0, lambda s: k_arc * (1.0 - s / 18.0)),
    RoadSegment(20.0, lambda s: k_entry * math.sin(math.pi * s / 20.0)),
    RoadSegment(150.0, lambda _s: 0.0),
  ])


@dataclass
class CameraMount:
  """Camera mount geometry and openpilot calibrationd convergence state."""
  pitch_deg: float = 0.0
  yaw_deg: float = 0.0
  lateral_offset_m: float = 0.0  # + = mounted right of vehicle centerline

  def residual_yaw_rad(self, t: float) -> float:
    """openpilot calibrationd calibrates mount yaw inside +/-4 deg before engage, leaving ~0.08 deg residual; excess beyond +/-4 deg remains."""
    corrected = max(-CALIB_YAW_MAX_ABS_DEG, min(CALIB_YAW_MAX_ABS_DEG, self.yaw_deg))
    excess = self.yaw_deg - corrected
    small_residual = 0.08 * math.copysign(1.0, self.yaw_deg) if abs(self.yaw_deg) > 0.1 else 0.0
    return math.radians(excess + small_residual * math.exp(-t / 8.0))

  def residual_pitch_rad(self, t: float) -> float:
    """openpilot calibrationd calibrates mount pitch inside [-8, +13] deg before engage, leaving ~0.15 deg residual; excess remains."""
    corrected = max(CALIB_PITCH_MIN_DEG, min(CALIB_PITCH_MAX_DEG, self.pitch_deg))
    excess = self.pitch_deg - corrected
    small_residual = 0.15 * math.copysign(1.0, self.pitch_deg) if abs(self.pitch_deg) > 0.1 else 0.0
    return math.radians(excess + small_residual * math.exp(-t / 8.0))


@dataclass
class TrafficActor:
  """Scripted dynamic vehicle in Frenet coordinates (s along road, d lateral from ego lane center).
  Sign convention: +d = left of ego lane center, -d = right of ego lane center.
  """
  actor_id: str
  s: float
  d: float
  v: float
  length_m: float = 4.6
  width_m: float = 1.90
  d_fn: Callable[[float, float], float] | None = None  # (t, ego_s) -> d
  v_fn: Callable[[float, float], float] | None = None  # (t, ego_s) -> v
  kind: str = "car"
  prev_d: float | None = None

  def step(self, dt: float, t: float, ego_s: float) -> None:
    self.prev_d = self.d
    if self.v_fn is not None:
      self.v = max(0.0, float(self.v_fn(t, ego_s)))
    self.s += self.v * dt
    if self.d_fn is not None:
      self.d = float(self.d_fn(t, ego_s))


@dataclass
class EgoState:
  """Ego vehicle state in Frenet frame relative to target lane center.
  +d = left of lane center, -d = right of lane center.
  +psi = heading left of road tangent, +curvature = curving left.
  """
  s: float = 0.0
  d: float = 0.0
  psi: float = 0.0
  v: float = 20.0
  a: float = 0.0
  steer_angle_deg: float = 0.0
  steer_rate_deg_s: float = 0.0
  curvature: float = 0.0
  lat_accel: float = 0.0
  lat_jerk: float = 0.0
  long_jerk: float = 0.0
  steer_delay_buf: list[float] = field(default_factory=list)


class TeslaModelYPlant:
  """100 Hz Tesla Model Y plant with steering actuator delay and longitudinal lag."""

  def __init__(self, initial_v: float, initial_d: float = 0.0, steer_delay_s: float = 0.10):
    self.wheelbase = MODEL_Y_WHEELBASE_M
    self.steer_ratio = MODEL_Y_STEER_RATIO
    self.delay_steps = max(1, int(round(steer_delay_s / DT_SIM)))
    self.state = EgoState(
      s=0.0,
      d=initial_d,
      psi=0.0,
      v=initial_v,
      a=0.0,
      steer_angle_deg=0.0,
      steer_delay_buf=[0.0] * self.delay_steps,
    )
    self._prev_lat_accel = 0.0
    self._prev_a = 0.0

  def step(self, cmd_steer_angle_deg: float, cmd_accel: float, road: Road, dt: float = DT_SIM) -> EgoState:
    st = self.state
    # 1. Steering actuator delay + first-order EPS tracking (tau = 0.04 s)
    st.steer_delay_buf.append(cmd_steer_angle_deg)
    delayed_cmd = st.steer_delay_buf.pop(0)
    prev_steer = st.steer_angle_deg
    alpha_steer = dt / (0.04 + dt)
    st.steer_angle_deg += alpha_steer * (delayed_cmd - st.steer_angle_deg)
    st.steer_rate_deg_s = (st.steer_angle_deg - prev_steer) / dt

    # 2. Longitudinal actuator dynamics (tau = 0.12 s, Tesla regen/motor response)
    cmd_accel = max(-4.5, min(2.5, cmd_accel))
    alpha_long = dt / (0.12 + dt)
    st.a += alpha_long * (cmd_accel - st.a)
    st.long_jerk = (st.a - self._prev_a) / dt
    self._prev_a = st.a

    st.v = max(0.0, st.v + st.a * dt)

    # 3. Kinematic/dynamic bicycle model curvature (positive steer = left turn = +curvature)
    # Include mild understeer gradient matching Tesla Model Y at highway speeds
    wheel_angle_rad = math.radians(st.steer_angle_deg) / self.steer_ratio
    understeer_factor = 1.0 + 0.0008 * (st.v ** 2)
    st.curvature = math.tan(wheel_angle_rad) / (self.wheelbase * understeer_factor)

    # 4. Frenet kinematics
    k_road = road.curvature_at(st.s)
    denom = max(0.2, 1.0 - k_road * st.d)
    ds = st.v * math.cos(st.psi) / denom
    dd = st.v * math.sin(st.psi)
    dpsi = st.v * st.curvature - k_road * ds

    st.s += ds * dt
    st.d += dd * dt
    st.psi += dpsi * dt

    # 5. Lateral acceleration and lateral jerk
    st.lat_accel = (st.v ** 2) * st.curvature
    st.lat_jerk = (st.lat_accel - self._prev_lat_accel) / dt
    self._prev_lat_accel = st.lat_accel

    return st


def compute_traffic_signals(ego: EgoState, actors: list[TrafficActor], lane_width: float = DEFAULT_LANE_WIDTH_M,
                           long_safety: bool = False) -> dict:
  """Compute Tesla BSM signals, lead vehicle kinematics, and exact edge-to-edge clearances."""
  left_bsm = False
  right_bsm = False
  min_lat_gap = None
  min_any_gap = None
  lead_dist = None
  lead_v = None
  lead_kind = "car"
  left_close_dist = None   # lateral gap to closest left adjacent vehicle
  right_close_dist = None  # lateral gap to closest right adjacent vehicle

  half_ego_l = MODEL_Y_LENGTH_M / 2.0
  half_ego_w = MODEL_Y_WIDTH_M / 2.0

  for act in actors:
    ds = act.s - ego.s
    dd = act.d - ego.d  # + means actor is to the left of ego
    lon_gap = abs(ds) - (half_ego_l + act.length_m / 2.0)
    lat_gap = abs(dd) - (half_ego_w + act.width_m / 2.0)

    # Edge-to-edge Euclidean clearance (negative means overlap/collision)
    if lon_gap > 0 and lat_gap > 0:
      clearance = math.hypot(lon_gap, lat_gap)
    elif lon_gap <= 0 and lat_gap <= 0:
      clearance = max(lon_gap, lat_gap)  # negative overlap
    else:
      clearance = max(lon_gap, lat_gap)

    if min_any_gap is None or clearance < min_any_gap:
      min_any_gap = clearance

    # Lead vehicle detection (same lane: |dd| < 1.6 m and ahead).
    # With Heliora longitudinal safety, also treat cutting-in vehicles and
    # crossing / waiting pedestrians as leads before they fully enter the path.
    in_path = abs(dd) < 1.6
    ped = (getattr(act, "kind", "car") == "pedestrian") or act.length_m <= 1.0 or act.width_m <= 0.85
    cutting_in = False
    if long_safety and ds > 0.0:
      prev_d = getattr(act, "prev_d", None)
      actor_d = act.d - ego.d
      if ped and abs(actor_d) < 4.2 and ds < 95.0:
        in_path = True
      elif abs(actor_d) < max(4.1, lane_width * 1.15):
        # 100 Hz steps move |d| by ~0.01-0.02 m during a 2-3 s cut-in, so use a
        # small epsilon rather than a 1.5 cm gate that can miss the manoeuvre.
        if prev_d is not None and abs(act.d) + 1e-4 < abs(prev_d):
          cutting_in = True
        elif abs(actor_d) < 2.4:
          cutting_in = True
    if ds > 0.0 and (in_path or cutting_in):
      d_lead = ds - (half_ego_l + act.length_m / 2.0)
      if lead_dist is None or d_lead < lead_dist:
        lead_dist = d_lead
        lead_v = act.v
        lead_kind = "pedestrian" if ped else getattr(act, "kind", "car")

    # Tesla blind-spot / adjacent vehicle zone: longitudinal [-12 m, +10 m], adjacent lane
    if -12.0 <= ds <= 10.0 and 1.2 <= abs(dd) <= lane_width * 1.35:
      if dd > 0:
        left_bsm = True
        if left_close_dist is None or lat_gap < left_close_dist:
          left_close_dist = lat_gap
      else:
        right_bsm = True
        if right_close_dist is None or lat_gap < right_close_dist:
          right_close_dist = lat_gap
      if min_lat_gap is None or lat_gap < min_lat_gap:
        min_lat_gap = lat_gap

  return {
    "left_bsm": left_bsm,
    "right_bsm": right_bsm,
    "lead_dist": lead_dist,
    "lead_v": lead_v,
    "lead_kind": lead_kind,
    "min_lat_gap": min_lat_gap,
    "min_any_gap": min_any_gap,
    "left_close_dist": left_close_dist,
    "right_close_dist": right_close_dist,
  }
