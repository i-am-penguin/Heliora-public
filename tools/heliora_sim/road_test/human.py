"""Drivers to compare the car with.

SKILLED uses the skilled and attentive human driver of UN Regulation 157 (Annex 4, Appendix 3): 0.4 s to judge a risk,
0.75 s more until braking starts, then 0.6 s to reach 0.774 g. A road user moving sideways becomes a risk once it is
0.375 m off its line. Everyday driving in between is an intelligent-driver-model follower with a 1.5 s gap.

CAR_LIMIT is not a driver. It answers at once and uses the car's full 3.48 m/s^2, so what it hits cannot be avoided
by the planner's braking. CAR_SIGHT is the same with the range that the camera is given here, so what only CAR_SIGHT hits
was seen too late.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from tools.heliora_sim.perception import RANGE_M
from tools.heliora_sim.physics import DT_SIM, MODEL_Y_LENGTH_M
from tools.heliora_sim.road_test.sight import visible
from tools.heliora_sim.road_test.world import Actor, idm, overlap_m

G = 9.81
RISK_SHIFT_M = 0.375


@dataclass(frozen=True)
class DriverModel:
  name: str
  judge_s: float
  react_s: float
  brake: float
  ramp_s: float  # time from no braking to full braking
  range_m: dict[str, float]


SKILLED = DriverModel("skilled driver", 0.4, 0.75, 0.774 * G, 0.6, {"day": 250.0, "night": 100.0, "haze": 80.0})
CAR_LIMIT = DriverModel("car limit", 0.0, 0.15, 3.48, 0.35, {"day": 250.0, "night": 100.0, "haze": 80.0})
CAR_SIGHT = DriverModel("car limit and sight", 0.0, 0.15, 3.48, 0.35, RANGE_M["vehicle"])


class Driver:
  def __init__(self, model: DriverModel, v_set: float, weather: str, friction: float) -> None:
    self.model, self.v_set = model, v_set
    self.range_m = model.range_m[weather]
    self.brake = min(model.brake, friction * G * 0.9)
    self.risk_since: dict[str, float] = {}
    self.seen: deque[dict[str, tuple[float, float, float]]] = deque(maxlen=max(1, round(model.react_s / DT_SIM)))
    self.a = 0.0

  def _in_the_way(self, act: Actor, gap: float, ego_d: float, v: float) -> bool:
    """On our path now, or it will be by the time we get there."""
    if overlap_m(ego_d, act.d, act.width) > 0.0:
      return True
    shifted = abs(act.d - act.d0) > RISK_SHIFT_M or act.length < 3.0
    towards = act.vd * (ego_d - act.d) > 0.0
    if not (shifted and towards and abs(act.vd) > 0.2):
      return False
    arrive = max(0.0, gap) / max(v - act.v, 0.5)
    to_edge = -overlap_m(ego_d, act.d, act.width) / abs(act.vd)
    across = (act.width + 2.0) / abs(act.vd)
    leave = arrive + (act.length + MODEL_Y_LENGTH_M) / max(v - act.v, 0.5)
    return to_edge < leave + 0.5 and to_edge + across > arrive - 0.5

  def update(self, t: float, actors: list[Actor], ego_s: float, ego_d: float, v: float) -> float:
    now: dict[str, tuple[float, float, float]] = {}
    for act in actors:
      gap = act.gap(ego_s)
      if gap < -1.0 or not visible(act, actors, ego_s, ego_d, self.range_m) or not self._in_the_way(act, gap, ego_d, v):
        self.risk_since.pop(act.name, None)
        continue
      since = self.risk_since.setdefault(act.name, t)
      if t - since >= self.model.judge_s or t < 0.02:
        now[act.name] = (gap, act.v, act.a)
    self.seen.append(now)
    known = self.seen[0]

    want = idm(v, v, 1e4, self.v_set)
    hard = 0.0
    for name, (_gap, v_old, a_old) in known.items():
      if name not in now:
        continue
      gap, v_lead = now[name][0], v_old
      want = min(want, idm(v, v_lead, max(gap, 0.3), self.v_set))
      hard = max(hard, needed_decel(v, v_lead, a_old, gap, self.brake))
    want = max(want, -3.0)
    rate = self.brake / self.model.ramp_s
    if hard > 2.5:
      want = -self.brake if hard > 4.0 or hard > 0.75 * self.brake else min(want, -1.15 * hard)
    else:
      rate = 2.5
    self.a += max(-rate * DT_SIM, min(rate * DT_SIM, want - self.a))
    return self.a


def needed_decel(v: float, v_lead: float, a_lead: float, gap: float, most: float) -> float:
  """Constant braking that keeps 2 m of space, for a lead that keeps doing what it is doing."""
  room = max(gap - 2.0, 0.3)
  if a_lead < -0.5 and v_lead > 0.0:  # it is braking: both come to a stop
    stop = v_lead ** 2 / (2.0 * -a_lead)
    to_stop = v ** 2 / (2.0 * (room + stop))
    closing = max(0.0, v - v_lead)
    return min(most * 1.5, max(to_stop, closing ** 2 / (2.0 * room)))
  closing = v - v_lead
  return min(most * 1.5, closing ** 2 / (2.0 * room)) if closing > 0.0 else 0.0
