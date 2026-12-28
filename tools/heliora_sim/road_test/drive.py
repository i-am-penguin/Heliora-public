"""Drive a scenario and score it."""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from tools.heliora_sim.branch_hooks import BranchStack
from tools.heliora_sim.physics import DT_SIM, MODEL_Y_WIDTH_M, EgoState, TeslaModelYPlant, compute_traffic_signals
from tools.heliora_sim.road_test.human import CAR_LIMIT, CAR_SIGHT, G, SKILLED, Driver, DriverModel
from tools.heliora_sim.road_test.world import LANE_M, Scenario, overlap_m

LANE_ROOM_M = (LANE_M - MODEL_Y_WIDTH_M) / 2.0
BUMP_COMFORT_KPH = 25.0
FALSE_BRAKE = 1.5  # m/s^2, where nothing calls for braking
MIN_HEADWAY_S = 0.8  # closer than this for 2 s is tailgating
BRAKE_ON, BRAKE_OFF = -0.6, -0.1  # one press of the pedal and its release


@dataclass
class Drive:
  driver: str
  collision: str = ""  # who was hit
  impact_kph: float = 0.0
  hit_from_behind: bool = False
  hit_was_reported: bool = True  # whether the planner was told about what was hit
  min_ttc_s: float = math.inf
  min_gap_m: float = math.inf
  tailgating_s: float = 0.0
  max_decel: float = 0.0
  max_decel_2s: float = 0.0  # mean over 2 s, as ISO 15622 measures it
  max_jerk: float = 0.0  # how fast braking builds, over 0.1 s
  max_jerk_1s: float = 0.0  # mean over 1 s, as ISO 15622 measures it
  harsh_brakes: int = 0  # the gate's rule, outside emergencies
  over_iso: bool = False  # over the ISO 15622 comfort limits, outside emergencies
  pulses: int = 0  # brake, release and brake again within 4 s
  brake_t: float = math.inf  # first braking after the hazard started
  max_offset_m: float = 0.0
  max_shift_m: float = 0.0  # what the lateral buffer asked for
  min_side_gap_m: float = math.inf
  lane_departure: bool = False
  bump_kph: float = 0.0
  stuck: bool = False
  end_kph: float = 0.0
  distance_m: float = 0.0
  trace: list[tuple[float, ...]] = field(default_factory=list, repr=False)

  def summary(self) -> dict:
    out = asdict(self)
    out.pop("trace")
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


class _Plant(TeslaModelYPlant):
  """Adds slope, side wind and a slippery road to the simulator's Model Y.

  Openpilot does not correct for slope on this car. The car is asked for an acceleration and is taken to make up for the
  slope itself within about a second.
  """

  def __init__(self, sc: Scenario) -> None:
    super().__init__(initial_v=sc.v_kph / 3.6)
    self.sc = sc
    self.slope = -G * math.sin(math.atan(sc.grade))
    self.pull = 0.0 if sc.v_kph > 0.0 else self.slope  # the part of the slope that is not made up for

  def drive(self, steer_deg: float, accel: float) -> EgoState:
    grip = self.sc.friction * G * 0.9
    self.pull -= self.pull * DT_SIM
    self.step(steer_deg, max(accel, -grip + self.slope - self.pull), self.sc.road, DT_SIM)
    st = self.state
    if st.v > 0.0:
      st.v = max(0.0, st.v + self.pull * DT_SIM)
      st.d += 0.5 * self.sc.wind * DT_SIM ** 2
      st.psi += self.sc.wind / max(st.v, 5.0) * DT_SIM * 0.15  # the part the tyres do not hold
    return st


class _Reference:
  """A driver model in the same car, perfectly centred in the lane."""

  def __init__(self, sc: Scenario, model: DriverModel) -> None:
    self.driver = Driver(model, (sc.set_kph or sc.v_kph) / 3.6, sc.weather, sc.friction)
    self.state = EgoState(v=sc.v_kph / 3.6)

  def drive(self, a: float) -> EgoState:
    st = self.state
    if st.v <= 0.0 and a < 0.0:
      a = 0.0
    st.a = a
    st.v = max(0.0, st.v + a * DT_SIM)
    st.s += st.v * DT_SIM
    return st


def drive(sc: Scenario, stack: BranchStack | None, driver: str = "car", keep_trace: bool = False) -> Drive:
  """driver is car, car_options (with the options that are off by default), human, limit, sight, or asleep, who does nothing."""
  sc = copy.deepcopy(sc)
  out = Drive(driver)
  is_car = driver.startswith("car")
  if is_car:
    from tools.heliora_sim.road_test.car import Car
    assert stack is not None
    controls = Car(stack, sc, options_on=driver == "car_options")
    plant = _Plant(sc)
    ego = plant.state
  else:
    reference = _Reference(sc, {"human": SKILLED, "limit": CAR_LIMIT, "sight": CAR_SIGHT, "asleep": SKILLED}[driver])
    ego = reference.state

  accel, speed, offsets = [], [], []
  emergency_until = -1.0
  emergencies = []
  stopped_free_s = 0.0
  hazard_t = math.inf
  steps = round(sc.duration / DT_SIM)
  for i in range(steps):
    t = i * DT_SIM
    for act in sc.actors:
      act.step(t, DT_SIM, ego.s, ego.d, ego.v)
      if act.hazard and act.first_move_t is not None:
        hazard_t = min(hazard_t, act.first_move_t)

    prev_s = ego.s
    if is_car:
      sig = compute_traffic_signals(ego, sc.actors, LANE_M) if sc.actors else {"left_bsm": False, "right_bsm": False}
      steer, a_cmd = controls.update(t, ego, sc.actors, sc.road, bool(sig["left_bsm"]), bool(sig["right_bsm"]))
      ego = plant.drive(steer, a_cmd)
      controls.pull = plant.pull
      out.max_shift_m = max(out.max_shift_m, abs(controls.shift))
    else:
      ego = reference.drive(0.0 if driver == "asleep" else reference.driver.update(t, sc.actors, ego.s, ego.d, ego.v))
    accel.append(ego.a if ego.v > 0.01 else 0.0)
    speed.append(ego.v)
    offsets.append(ego.d)
    for bump in sc.bumps:
      if prev_s < bump <= ego.s:
        out.bump_kph = max(out.bump_kph, ego.v * 3.6)

    lead_gap = math.inf
    for act in sc.actors:
      gap = act.gap(ego.s)
      side = -overlap_m(ego.d, act.d, act.width)
      if gap <= 0.0 and gap > -(act.length + 4.797) and not act.follows_ego:
        out.min_side_gap_m = min(out.min_side_gap_m, side)
      if side >= 0.0:
        continue
      if gap <= 0.0 and gap > -(act.length + 4.797):
        out.collision, out.impact_kph = act.name, abs(ego.v - act.v) * 3.6
        out.hit_from_behind = act.follows_ego
        out.hit_was_reported = not is_car or act.name in controls.reported
        if abs(act.vd) > 0.5:
          out.impact_kph = math.hypot(ego.v - act.v, act.vd) * 3.6
        break
      if gap > 0.0:
        lead_gap = min(lead_gap, gap)
        out.min_gap_m = min(out.min_gap_m, gap)
        closing = ego.v - act.v
        if closing > 0.3:
          ttc = gap / closing
          out.min_ttc_s = min(out.min_ttc_s, ttc)
          # stopping in the space left takes more than the ISO limit, or contact is under 3 s away
          if ttc < 3.0 or closing ** 2 / (2.0 * max(0.5, gap - 2.0)) > 3.0:
            emergency_until = t + 1.0
    emergencies.append(t <= emergency_until)
    if keep_trace and i % 10 == 0:
      out.trace.append((t, ego.s, ego.v, accel[-1], ego.d, lead_gap))
    if out.collision:
      break

    if ego.v > 3.0 and lead_gap < MIN_HEADWAY_S * ego.v:
      out.tailgating_s += DT_SIM
    if ego.v < 0.1 and lead_gap > 15.0 and t > 1.0:
      stopped_free_s += DT_SIM
    elif ego.v > 1.0:
      stopped_free_s = 0.0

  _score(out, np.array(accel), np.array(speed), np.array(emergencies), hazard_t)
  out.max_offset_m = float(np.max(np.abs(offsets))) if is_car else 0.0
  out.lane_departure = out.max_offset_m > LANE_ROOM_M
  out.stuck = stopped_free_s > 5.0
  out.end_kph, out.distance_m = ego.v * 3.6, ego.s
  return out


def harsh_limits(v: float) -> tuple[float, float]:
  """Hardest comfortable braking (m/s^2) and jerk (m/s^3) of ISO 15622 and ISO 22179.

  The same as in scripts/holdout_metrics.py, which the test runner can't import: it finds tools/scripts first.
  """
  return float(np.interp(v, [5.0, 20.0], [5.0, 3.5])), float(np.interp(v, [5.0, 20.0], [5.0, 2.5]))


def _score(out: Drive, accel: np.ndarray, speed: np.ndarray, emergency: np.ndarray, hazard_t: float) -> None:
  n = len(accel)
  if n < 2:
    return
  out.max_decel = float(max(0.0, -accel.min()))
  position = np.concatenate([[0.0], np.cumsum(accel) * DT_SIM])
  two, one, tenth = round(2.0 / DT_SIM), round(1.0 / DT_SIM), round(0.1 / DT_SIM)
  decel_2s = -(position[two:] - position[:-two]) / 2.0 if n >= two else np.zeros(1)
  jerk_1s = -(accel[one:] - accel[:-one]) if n > one else np.zeros(1)
  jerk = -(accel[tenth:] - accel[:-tenth]) / 0.1 if n > tenth else np.zeros(1)
  moving = speed > 0.3  # the settling of the car as it stops is not braking
  out.max_decel_2s = float(max(0.0, decel_2s.max()))
  out.max_jerk_1s = float(max(0.0, jerk_1s.max()))
  out.max_jerk = float(max(0.0, jerk.max()))

  for i in range(one, n):
    decel_lim, jerk_lim = harsh_limits(speed[i])
    if emergency[i] or emergency[max(0, i - one)]:
      continue
    if -accel[i] > decel_lim or jerk_1s[i - one] > jerk_lim:
      out.over_iso = True
      break
  raw_jerk = np.diff(accel, prepend=accel[0]) / DT_SIM
  was = False
  for i in range(n):
    decel_lim, jerk_lim = harsh_limits(speed[i])
    harsh = -accel[i] > decel_lim or -raw_jerk[i] > jerk_lim
    now = bool(harsh and moving[i] and i >= one and not emergency[i])
    out.harsh_brakes += now and not was
    was = now

  released_t = -math.inf
  braking = False
  for i in range(n):
    if not braking and accel[i] < BRAKE_ON and moving[i]:
      braking = True
      out.pulses += i * DT_SIM - released_t < 4.0
    elif braking and accel[i] > BRAKE_OFF:
      braking = False
      released_t = i * DT_SIM if moving[i] else -math.inf
  if math.isfinite(hazard_t):
    later = np.nonzero(accel[int(hazard_t / DT_SIM):] < BRAKE_ON)[0]
    if len(later):
      out.brake_t = float(later[0] * DT_SIM)


@dataclass
class Result:
  scenario: Scenario
  car: Drive
  human: Drive
  limit: Drive
  sight: Drive

  @property
  def problems(self) -> list[str]:
    """What the car did worse than a skilled driver has to be."""
    car, sc = self.car, self.scenario
    found = []
    if car.collision and not car.hit_from_behind and not self.unavoidable:
      found.append("collision")
    if car.hit_from_behind and not self.human.collision:
      found.append("rear_ended")
    if car.lane_departure:
      found.append("lane_departure")
    if sc.no_brake and car.max_decel > FALSE_BRAKE:
      found.append("false_brake")
    if car.stuck and sc.must_go:
      found.append("stuck")
    if sc.bumps and car.bump_kph > BUMP_COMFORT_KPH:
      found.append("bump_too_fast")
    if car.tailgating_s > max(2.0, self.human.tailgating_s + 1.0):
      found.append("tailgating")
    return found

  @property
  def unavoidable(self) -> bool:
    """A skilled driver hits it too, and at least as hard."""
    return bool(self.human.collision) and self.car.impact_kph <= self.human.impact_kph + 5.0

  @property
  def cause(self) -> str:
    """What stood in the way of avoiding the collision."""
    if not self.car.collision or self.car.hit_from_behind:
      return ""
    if not self.car.hit_was_reported:
      return "not_detected"
    if self.limit.collision:
      return "brake_limit"  # needs more than the car's 3.48 m/s^2
    return "camera_range" if self.sight.collision else "planning"

  def row(self) -> dict:
    sc = self.scenario
    return {"name": sc.name, "family": sc.family, "problems": self.problems, "cause": self.cause, "unavoidable": bool(self.car.collision) and self.unavoidable,
            "car": self.car.summary(), "human": self.human.summary(), "limit": self.limit.summary()}


def run(sc: Scenario, stack: BranchStack, options_on: bool = False) -> Result:
  return Result(sc, drive(sc, stack, "car_options" if options_on else "car"), drive(sc, None, "human"), drive(sc, None, "limit"), drive(sc, None, "sight"))
