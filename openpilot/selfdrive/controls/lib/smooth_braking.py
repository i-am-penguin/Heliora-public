"""Make lead braking start earlier, build gently and let go without pulsing.

Three parts, all in the planner and all inside the existing accel limits:
  * ``EarlyBrake``: the steady deceleration that would settle behind a slowing or
    stopped lead. Starting it now means a lower peak later. It can only add braking.
  * ``BrakeJerkLimiter``: caps how fast braking builds and releases. The cap follows
    ISO 15622 (5 m/s^3 at low speed, 2.5 m/s^3 at highway speed), widens as the
    hazard gets closer and is gone completely in an emergency, so full braking is
    never delayed when it is needed.
  * ``StandstillHold``: one noisy frame does not let the brakes go behind a stopped lead.
"""
import math

import numpy as np

from opendbc.car import rate_limit
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL

REACTION_T = 0.3  # s, actuator delay plus one or two planner frames
CONTACT_MARGIN = 4.0  # m kept in hand when judging how urgent a lead is
SETTLE_GAP = 6.0  # m, same standstill gap as the MPC
SETTLE_T = 1.0  # s, headway to settle at behind a lead that keeps moving
LEAD_ACCEL_DEADZONE = 0.3  # m/s^2, noise in a cruising lead's acceleration
EARLY_BRAKE_BP = [0.6, 1.2]  # m/s^2 needed: ignore below, act fully above
EARLY_BRAKE_CLOSING_BP = [0.2, 1.0]  # m/s, a braking car that still pulls away needs no response
EARLY_BRAKE_SPEED_BP = [5.0, 10.0]  # m/s, fades out in stop-and-go, where the MPC is already smooth
HIGHWAY_BP = [22.0, 30.0]  # m/s
HIGHWAY_LEAD_MARGIN = 1.35  # traffic ahead of a braking lead often stops harder than the lead does so far
LOST_LEAD_T = 1.0  # s to keep braking for a lead that vanished while we braked for it
EARLY_BRAKE_JERK = 1.5  # m/s^3
EARLY_BRAKE_MIN = 0.05  # m/s^2
EARLY_BRAKE_MAX = 2.5  # m/s^2, harder braking is left to the MPC

BRAKE_JERK_BP = [5.0, 20.0]  # m/s
BRAKE_JERK_V = [4.0, 2.0]  # m/s^3, 20% inside ISO 15622 because a 20 Hz command ripples
RELEASE_JERK = 2.5  # m/s^3
URGENCY_BP = [2.0, 2.5, 2.9]  # m/s^2 of braking needed
URGENCY_V = [1.0, 2.0, 8.0]  # jerk cap multiplier, no cap at all above the last point
URGENT_TTC_BP = [3.2, 4.8]  # s, no jerk cap below the first point
URGENT_HEADWAY = 1.0  # s, no jerk cap this close behind a lead that is braking
URGENT_LEAD_ACCEL = -1.0  # m/s^2


def required_decel(v_ego: float, d_lead: float, v_lead: float, a_lead: float, margin: float) -> float:
  """Constant deceleration that keeps ``margin`` to a lead that holds ``a_lead`` until it stops."""
  v_lead = max(0.0, v_lead)
  closing = v_ego - v_lead
  gap = d_lead - margin - max(0.0, closing) * REACTION_T
  lead_decel = max(0.0, -a_lead)
  if closing <= 0.0 and lead_decel == 0.0:
    return 0.0
  if gap <= 0.5:
    return math.inf if closing > 0.0 else lead_decel
  # Match the lead's speed while it is still moving
  if closing > 0.0:
    match = lead_decel + closing ** 2 / (2.0 * gap)
    if lead_decel == 0.0 or 2.0 * gap / closing < v_lead / lead_decel:
      return match
  # Otherwise the lead stops first and we stop behind it
  return v_ego ** 2 / (2.0 * (gap + v_lead ** 2 / (2.0 * lead_decel))) if lead_decel > 0.0 else v_ego ** 2 / (2.0 * gap)


def present_leads(*leads) -> list:
  return [lead for lead in leads if lead is not None and lead.present]


def lead_urgency(v_ego: float, leads) -> float:
  """Braking needed in m/s^2 to stay clear of every lead. Infinite in an emergency."""
  need = 0.0
  for lead in leads:
    closing = v_ego - lead.vLead
    if lead.dRel < URGENT_HEADWAY * v_ego and lead.aLeadK < URGENT_LEAD_ACCEL and closing > 0.0:
      return math.inf
    if closing > 0.5:
      ttc = lead.dRel / closing
      if ttc < URGENT_TTC_BP[0]:
        return math.inf
      need = max(need, float(np.interp(ttc, URGENT_TTC_BP, [URGENCY_BP[-1], 0.0])))
    need = max(need, required_decel(v_ego, lead.dRel, lead.vLead, min(0.0, lead.aLeadK), CONTACT_MARGIN))
  return need


def settle_decel(v_ego: float, leads) -> float:
  """Steady deceleration that settles behind the most demanding lead."""
  need = 0.0
  for lead in leads:
    a_lead = min(0.0, lead.aLeadK + LEAD_ACCEL_DEADZONE) * float(np.interp(v_ego, HIGHWAY_BP, [1.0, HIGHWAY_LEAD_MARGIN]))
    # Behind a braking or stopped lead, plan for the stop. Otherwise settle at a moving headway.
    stopping = a_lead < 0.0 or lead.vLead < 1.0
    margin = SETTLE_GAP + (0.0 if stopping else SETTLE_T * lead.vLead)
    if lead.dRel > margin:
      closing = float(np.interp(v_ego - lead.vLead, EARLY_BRAKE_CLOSING_BP, [0.0, 1.0]))
      need = max(need, closing * required_decel(v_ego, lead.dRel, lead.vLead, a_lead, margin))
  need = min(need, EARLY_BRAKE_MAX)
  return need * float(np.interp(need, EARLY_BRAKE_BP, [0.0, 1.0]) * np.interp(v_ego, EARLY_BRAKE_SPEED_BP, [0.0, 1.0]))


class EarlyBrake:
  """Follows ``settle_decel`` slowly. It is a head start for the MPC, so it never has to hurry."""

  def __init__(self, dt=DT_MDL):
    self.dt = dt
    self.need = FirstOrderFilter(0.0, 0.3, dt)
    self.reset()

  def reset(self):
    self.need.x = 0.0
    self.a = math.inf
    self.lost_t = math.inf

  def update(self, v_ego: float, leads, a_prev: float) -> float:
    """Upper bound on acceleration, infinite when no early braking is wanted."""
    need = settle_decel(v_ego, leads)
    if leads:
      self.lost_t = 0.0 if need > EARLY_BRAKE_BP[0] else math.inf
    elif self.lost_t < LOST_LEAD_T:
      # It may have swerved around something that we can't see yet
      self.lost_t += self.dt
      need = self.need.x
    if self.need.update(need) < EARLY_BRAKE_MIN:
      self.a = math.inf
    else:
      # Ease off the gas from where we are, without a step
      a = max(a_prev, 0.0) if self.a == math.inf else self.a
      step = EARLY_BRAKE_JERK * self.dt
      self.a = rate_limit(-self.need.x, a, -step, step)
    return self.a


class BrakeJerkLimiter:
  def __init__(self, dt=DT_MDL):
    self.dt = dt

  def update(self, a_target: float, a_prev: float, v_ego: float, urgency: float) -> float:
    if a_target < a_prev:
      if urgency >= URGENCY_BP[-1]:
        return a_target
      jerk = np.interp(v_ego, BRAKE_JERK_BP, BRAKE_JERK_V) * np.interp(urgency, URGENCY_BP, URGENCY_V)
      # Easing off the gas is not braking
      return float(max(a_target, min(a_prev, 0.0) - jerk * self.dt))
    return float(min(a_target, a_prev + RELEASE_JERK * self.dt))


class StandstillHold:
  """Debounce the release at a standstill.

  sunnypilot debounces every stop by 0.1 s. That is kept for a lead that drives off or is gone.
  Behind a lead that still looks stopped it takes a longer steady "go", so speed noise does not let the brakes go.
  """
  LEAD_MOVING_V = 0.7  # m/s, above the speed noise of a stopped lead
  CLOSE_LEAD_M = 12.0  # m, a stopped lead closer than this cannot vanish safely
  RELEASE_T = 0.1  # s
  STOPPED_LEAD_RELEASE_T = 0.5  # s
  LOST_STOPPED_LEAD_RELEASE_T = 3.5  # s

  def __init__(self, dt=DT_MDL):
    self.dt = dt
    self.reset()

  def reset(self):
    self.go_t = 0.0
    self.holding = False
    self.had_close_stopped_lead = False

  def update(self, should_stop: bool, standstill: bool, lead) -> bool:
    self.go_t = 0.0 if should_stop else self.go_t + self.dt
    lead_present = lead is not None and lead.present
    lead_stopped = lead_present and lead.vLead < self.LEAD_MOVING_V
    if standstill and lead_stopped and lead.dRel < self.CLOSE_LEAD_M:
      self.had_close_stopped_lead = True
    elif not standstill or (lead_present and lead.vLead >= self.LEAD_MOVING_V):
      self.had_close_stopped_lead = False
    if lead_stopped:
      release_t = self.STOPPED_LEAD_RELEASE_T
    elif not lead_present and self.had_close_stopped_lead:
      release_t = self.LOST_STOPPED_LEAD_RELEASE_T
    else:
      release_t = self.RELEASE_T
    self.holding = should_stop or (self.holding and standstill and self.go_t < release_t - 1e-6)
    if not self.holding:
      self.had_close_stopped_lead = False
    return self.holding
