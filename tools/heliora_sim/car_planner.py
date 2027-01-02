"""Run the car's own LongitudinalPlanner inside the closed-loop simulators.

The simulators normally brake with an IDM follower plus
``HelioraLongitudinalSafety.apply_lead``. The car never calls either: plannerd
runs ``LongitudinalPlanner.update``. This module feeds simulated traffic to that
planner in the messages it reads on the road, so a braking result here is a
result for the car's code.

What the planner sees is limited on purpose:
  * same class ranges, miss rates and occlusion as ``perception.py``
  * noisy distance and speed, delayed by a fixed latency
  * no radar, because this Model Y has none that openpilot can read
  * lead acceleration estimated from the noisy speed, never from ground truth
  * pedestrians, cyclists and debris are not leads, as in the driving model
"""
from __future__ import annotations

import atexit
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from tools.heliora_sim.perception import MISS_P, RANGE_M, actor_class, weather_bin
from tools.heliora_sim.physics import DT_MODEL, MODEL_Y_LENGTH_M, EgoState, TrafficActor


class _Default(dict):
  def __init__(self, value) -> None:
    super().__init__()
    self.value = value

  def __missing__(self, _key):
    return self.value


class _SimMessages(dict):
  """SubMaster fields the planner and FSDRuntime read. A plain dict raises inside the overlay.

  Missing alive made _tesla_sides log every tick and treat Tesla blind-spot warnings as unknown.
  Missing carControl made the green-light check raise. Both exceptions are caught, so the suite
  still finished, but stderr filled with tracebacks.
  """

  def __init__(self) -> None:
    super().__init__()
    self.seen = _Default(True)
    self.alive = _Default(False)
    self.valid = _Default(True)
    self.logMonoTime = _Default(0)
    self.recv_frame = _Default(0)

  @property
  def data(self) -> "_SimMessages":
    return self


def _planner_messages(*, radar, model, car_state, controls, selfdrive, vehicle, car_control) -> _SimMessages:
  sm = _SimMessages()
  sm["radarState"] = radar
  sm["modelV2"] = model
  sm["carState"] = car_state
  sm["controlsState"] = controls
  sm["selfdriveState"] = selfdrive
  sm["vehicleParameters"] = vehicle
  sm["carControl"] = car_control
  for service in ("radarState", "modelV2", "carState", "controlsState", "selfdriveState", "vehicleParameters", "carControl"):
    sm.seen[service] = True
    sm.alive[service] = True
    sm.valid[service] = True
  return sm


LATENCY_FRAMES = 3  # 0.15 s, the middle of the vehicle latency band
IN_PATH_M = 1.6
MIN_CLOSING_LAT_V = 0.25  # m/s, below this a neighbour is not predicted to cut in
MAX_COAST_S = 0.5
RADAR_TO_CAMERA = 1.52

_prefix = None


def _isolate_params() -> None:
  """Use throwaway Params so a run never reads or changes the user's settings."""
  global _prefix
  if _prefix is None:
    from openpilot.common.prefix import OpenpilotPrefix
    _prefix = OpenpilotPrefix(shared_download_cache=True)
    _prefix.__enter__()
    atexit.register(_prefix.__exit__, None, None, None)


@dataclass
class _Track:
  """Alpha-beta filtered view of one vehicle."""
  d: float
  v: float
  y: float
  a: float = 0.0
  vy: float = 0.0
  hits: int = 1
  age: float = 0.0  # s since last seen

  def predict(self, v_ego: float) -> None:
    self.v = max(0.0, self.v + self.a * DT_MODEL)
    self.d += (self.v - v_ego) * DT_MODEL
    self.y += self.vy * DT_MODEL
    self.age += DT_MODEL

  def correct(self, d: float, v: float, y: float) -> None:
    self.d += 0.25 * (d - self.d)
    ev = v - self.v
    # Same Kalman gains that radard uses at 20 Hz.
    self.v = max(0.0, self.v + 0.199 * ev)
    self.a = float(np.clip(self.a + 0.286 * ev, -9.0, 4.0))
    ey = y - self.y
    self.y += 0.20 * ey
    self.vy += 0.022 * ey / DT_MODEL
    self.hits += 1
    self.age = 0.0


@dataclass
class CarPlannerDriver:
  CP: object
  long_safety: bool = False
  weather: str = "day"
  tracks: dict[str, _Track] = field(default_factory=dict)

  def reset(self, v_ego: float, weather: str = "clear", seed: int = 1) -> None:
    from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
    self.planner = LongitudinalPlanner(self.CP, init_v=v_ego)
    self.planner.params.put_bool("HelioraLongitudinalSafety", self.long_safety)
    self.weather = weather_bin(weather)
    self.rng = np.random.default_rng(seed + 917)
    self.tracks = {}
    self._delay: deque[list[tuple[str, float, float, float]]] = deque(maxlen=LATENCY_FRAMES + 1)

  def _measure(self, ego: EgoState, actors: list[TrafficActor]) -> list[tuple[str, float, float, float]]:
    out = []
    for act in actors:
      d_rel = act.s - ego.s - (MODEL_Y_LENGTH_M + act.length_m) / 2.0
      y_rel = act.d - ego.d
      reveal_s = getattr(act, "reveal_s", None)
      if (act.s <= ego.s + 0.4 or actor_class(act) != "vehicle" or act.kind == "debris" or abs(y_rel) > 4.5
          or d_rel > RANGE_M["vehicle"][self.weather] or (reveal_s is not None and ego.s < float(reveal_s))):
        continue
      hidden = any(o is not act and 0.6 < o.s - ego.s < act.s - ego.s - 1.5
                   and abs(o.d - ego.d) < 1.55 and abs(o.d - act.d) < 1.35 for o in actors)
      if hidden or self.rng.random() < MISS_P["vehicle"][self.weather]:
        continue
      out.append((act.actor_id,
                  max(0.3, d_rel + self.rng.normal(0.0, 0.25 + 0.012 * max(d_rel, 1.0))),
                  max(0.0, act.v + self.rng.normal(0.0, 0.5)),
                  y_rel + self.rng.normal(0.0, 0.12)))
    return out

  def _track(self, v_ego: float) -> None:
    for tr in self.tracks.values():
      tr.predict(v_ego)
    for name, d, v, y in self._delay[0]:
      if name in self.tracks:
        self.tracks[name].correct(d, v, y)
      else:
        self.tracks[name] = _Track(d, v, y)
    self.tracks = {k: t for k, t in self.tracks.items() if t.age <= MAX_COAST_S and t.d > 0.0}

  def _lead_at(self, horizon_s: float) -> _Track | None:
    """The nearest vehicle expected in the ego path ``horizon_s`` from now."""
    best = None
    for tr in self.tracks.values():
      if tr.hits < 3:
        continue
      moving_in = tr.y * tr.vy < 0.0 and abs(tr.vy) > MIN_CLOSING_LAT_V
      y = tr.y
      if moving_in:
        y = math.copysign(max(0.0, abs(tr.y) - abs(tr.vy) * horizon_s), tr.y)
      if abs(y) < IN_PATH_M and (best is None or tr.d < best.d):
        best = tr
    return best

  def update(self, ego: EgoState, actors: list[TrafficActor], v_cruise: float, a_free: float,
             should_stop: bool = False) -> tuple[float, bool]:
    """One 20 Hz planner step. ``a_free`` is the model's acceleration for the road without traffic."""
    from openpilot.cereal import log
    from opendbc.car.structs import car
    from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
    from openpilot.selfdrive.controls.radard import get_RadarState_from_vision
    from openpilot.selfdrive.modeld.constants import ModelConstants

    self._delay.append(self._measure(ego, actors))
    self._track(ego.v)

    model = log.ModelDataV2()
    model.action.desiredAcceleration = float(a_free)
    model.action.shouldStop = bool(should_stop)
    radar = log.RadarState()
    t = np.array(ModelConstants.LEAD_T_IDXS)
    for i, msg in enumerate(model.init('leadsV3', len(ModelConstants.LEAD_T_OFFSETS))):
      tr = self._lead_at(ModelConstants.LEAD_T_OFFSETS[i])
      msg.probTime = ModelConstants.LEAD_T_OFFSETS[i]
      msg.t = t.tolist()
      if tr is None:
        # The driving model always fills these arrays, with a low probability when no lead is seen.
        msg.prob = 0.02
        msg.x, msg.v, msg.a, msg.y = [150.0] * len(t), [float(ego.v)] * len(t), [0.0] * len(t), [0.0] * len(t)
        continue
      # The lead's braking fades over about 1.5 s, and it does not reverse.
      a = tr.a * np.exp(-t / 1.5)
      v = np.maximum(0.0, tr.v + tr.a * 1.5 * (1.0 - np.exp(-t / 1.5)))
      x = tr.d + RADAR_TO_CAMERA + np.concatenate([[0.0], np.cumsum(np.diff(t) * (v[1:] + v[:-1]) / 2.0)])
      msg.prob = 0.95
      msg.x, msg.v, msg.a, msg.y = x.tolist(), v.tolist(), a.tolist(), [-tr.y] * len(t)
      if i < 2:
        lead = log.RadarState.LeadData(**get_RadarState_from_vision(msg, ego.v, ego.v, 0.95))
        if i == 0:
          radar.leadOne = lead
        else:
          radar.leadTwo = lead

    self.planner.update(_planner_messages(
      radar=radar,
      model=model,
      car_state=car.CarState(vEgo=float(ego.v), aEgo=float(ego.a), standstill=ego.v < 0.01,
                             vCruise=float(v_cruise * 3.6), gearShifter='drive'),
      controls=log.ControlsState(longControlState=LongCtrlState.pid),
      selfdrive=log.SelfdriveState(personality=log.LongitudinalPersonality.standard),
      vehicle=log.VehicleParameters(),
      car_control=car.CarControl(enabled=True),
    ))
    return float(self.planner.output_a_target), bool(self.planner.output_should_stop)


def use_car_planner(stack, long_safety: bool = False) -> None:
  """Make every scenario run on ``stack`` brake with the car's planner."""
  _isolate_params()
  stack.car_planner = CarPlannerDriver(stack.CP, long_safety=long_safety)
