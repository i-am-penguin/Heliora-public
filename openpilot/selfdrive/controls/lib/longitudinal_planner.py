#!/usr/bin/env python3
import numpy as np

import openpilot.cereal.messaging as messaging
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.selfdrive.controls.lib.crossing_traffic import CrossingTraffic
from openpilot.selfdrive.controls.lib.crossing_users import CrossingUsers
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
from openpilot.selfdrive.controls.lib.free_road_speed import FreeRoadSpeed
from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import HelioraLongitudinalSafety, TESLA_ACCEL_MIN, TESLA_ACCEL_MAX
from openpilot.selfdrive.controls.lib.lead_check import Lead, LeadAccelCheck
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.early_roadworks import EarlyRoadworks
from openpilot.selfdrive.controls.lib.road_obstacles import CAP_DECEL, RoadObstacles
from openpilot.selfdrive.controls.lib.smooth_braking import BrakeJerkLimiter, EarlyBrake, StandstillHold, lead_urgency, present_leads, required_decel
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, LongitudinalPlanSource
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan, should_stop
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.common.swaglog import cloudlog
from openpilot.common.params import Params, UnknownKeyName
from openpilot.selfdrive.heliora.uae import apply_speed_limit_cap
from openpilot.selfdrive.heliora.fsd_runtime import FSDRuntime, apply_longitudinal
from openpilot.selfdrive.heliora.fsd_parity import clip_accel
from openpilot.selfdrive.heliora.speed_bump_vision import SeenBump
from openpilot.selfdrive.heliora.speed_bumps import SpeedBumpPlanner
from openpilot.selfdrive.heliora.stop_signs import SeenSign, StopSignMap, StopSignPlanner

J_CRUISE_VALS = [1.6, 1.2, 0.8, 0.6]
J_CRUISE_BP = [0., 10.0, 25., 40.]
A_CRUISE_MIN = -0.5
A_FORCE_DECEL_MIN = -1.2  # unresponsive driver, soft disable
OBJECT_TRACKS_MAX_AGE_S = 0.5
CROSSING_MARGIN = 3.0  # m to somebody who crosses
CROSSING_WAIT_DIST = 10.0  # m
CROSSING_MIN_DECEL = 0.6  # m/s^2, below this there is time to wait and see
CROSSING_EMERGENCY_DECEL = 1.8  # m/s^2, above this bypass MPC comfort weights for imminent collisions
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]


def get_cruise_accel(v_cruise, v_ego, a_cruise_prev, a_target_prev, dt, a_min=A_CRUISE_MIN):
  target_accel = np.clip(v_cruise - v_ego, a_min, ACCEL_MAX)
  j_cruise = np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS)
  target_accel = float(np.clip(target_accel, min(a_cruise_prev, a_target_prev) - j_cruise * dt, a_cruise_prev + j_cruise * dt))

  return target_accel


class LongitudinalPlanner:
  def __init__(self, CP, init_v=0.0, init_a=0.0, dt=DT_MDL):
    self.CP = CP
    self.mpc = LongitudinalMpc(dt=dt)
    self.fcw = False
    self.dt = dt
    self.accel_boost = AccelBoost()
    self.curve_speed = CurveSpeed(dt)
    self.early_brake = EarlyBrake(dt)
    self.crossing_users = CrossingUsers(dt)
    self.road_obstacles = RoadObstacles(dt)
    self.crossing_traffic = CrossingTraffic(dt)
    self.lead_checks = [LeadAccelCheck(dt), LeadAccelCheck(dt)]
    self.brake_jerk_limiter = BrakeJerkLimiter(dt)
    self.standstill_hold = StandstillHold(dt)

    # Heliora UAE (speed-affecting options default OFF)
    self.params = Params()
    self.uae_sl_control = False
    self.uae_sl_offset_kph = 0
    self.uae_curve_slowdown = False
    self.uae_speed_limit_kph = 0.0
    self.uae_fog_control = False
    self.uae_school_zone_control = False
    self.uae_roundabout_yield = False
    self.uae_params_frame = 0
    self.update_uae_params()
    self.fsd = FSDRuntime(self.params)
    self.fsd.road_obstacles = self.road_obstacles

    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.a_cruise = init_a
    self.output_a_target = init_a
    self.output_should_stop = False

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)
    tesla_limits = getattr(CP, "brand", "") == "tesla"
    self.heliora_long_safety = HelioraLongitudinalSafety(
      delay_s=float(getattr(CP, "longitudinalActuatorDelay", 0.15)),
      a_min=TESLA_ACCEL_MIN if tesla_limits else ACCEL_MIN,
      a_max=TESLA_ACCEL_MAX if tesla_limits else ACCEL_MAX,
    )
    try:
      self._heliora_params = Params()
    except Exception:
      self._heliora_params = None
    self.extra_lead = None
    self.rear_cross_decel = 0.0
    self.speed_limit_mps = None
    self.speed_bumps = SpeedBumpPlanner(dt)
    self.seen_bumps: list[SeenBump] | None = None  # set by plannerd when a new camera result arrives
    self.seen_bumps_age = 0.0
    self.stop_signs_enabled = False
    self.stop_signs = StopSignPlanner(dt)
    self.sign_maps = {"stop": StopSignMap(), "giveWay": StopSignMap(kind="give_way_signs")}
    self.seen_signs: list[SeenSign] | None = None  # set by plannerd when a new camera result arrives
    self.seen_signs_age = 0.0
    self.free_road = FreeRoadSpeed(dt)  # plannerd gives it the road edges
    self.early_roadworks = EarlyRoadworks(dt)
    self.early_roadworks_enabled = False

  def update_uae_params(self):
    try:
      uae = self.params.get_bool("HelioraUAE")
      self.uae_sl_control = uae and self.params.get_bool("HelioraUAESpeedLimitControl") and self.CP.openpilotLongitudinalControl
      self.uae_curve_slowdown = uae and self.params.get_bool("HelioraUAECurveSlowdown") and self.CP.openpilotLongitudinalControl
      offset = self.params.get("HelioraUAESpeedLimitOffsetKph", return_default=True)
      self.uae_sl_offset_kph = int(offset) if offset is not None else 0
      self.uae_fog_control = uae and self.params.get_bool("HelioraUAEFogSpeedControl") and self.CP.openpilotLongitudinalControl
      self.uae_school_zone_control = uae and self.params.get_bool("HelioraUAESchoolZoneControl") and self.CP.openpilotLongitudinalControl
      self.uae_roundabout_yield = uae and self.params.get_bool("HelioraUAERoundaboutYield") and self.CP.openpilotLongitudinalControl
      fused = self.params.get("HelioraUAEFusedLimitKph", return_default=True)
      can_lim = self.params.get("HelioraUAESpeedLimitKph", return_default=True)
      f_val = float(fused) if fused is not None else 0.0
      c_val = float(can_lim) if can_lim is not None else 0.0
      if f_val > 0.0 and c_val > 0.0:
        self.uae_speed_limit_kph = min(f_val, c_val)
      else:
        self.uae_speed_limit_kph = f_val if f_val > 0.0 else c_val
    except Exception:
      cloudlog.exception("Heliora UAE: failed to read params")
      self.uae_sl_control = False
      self.uae_curve_slowdown = False

    try:
      self.stop_signs_enabled = self.params.get_bool("HelioraStopSigns") and self.CP.openpilotLongitudinalControl
    except UnknownKeyName:  # prebuilt params library from before this option
      self.stop_signs_enabled = False
    try:
      self.early_roadworks_enabled = self.params.get_bool("HelioraEarlyRoadworks") and self.CP.openpilotLongitudinalControl
    except UnknownKeyName:  # prebuilt params library from before this option
      self.early_roadworks_enabled = False

  def update_stop_signs(self, sm, v_ego, a_prev, path, engaged, fsd_out):
    """Upper limit on acceleration, and whether to stay stopped."""
    if not self.stop_signs_enabled:
      self.fsd.notice = ""
      return float('inf'), False
    if getattr(sm, "updated", {}).get('gpsLocation', False):
      gps = sm['gpsLocation']
      if v_ego > 2.0 and gps.horizontalAccuracy < 15.0:  # a standing car has no heading
        for kind, signs in self.sign_maps.items():
          self.stop_signs.tracker.set_mapped(signs.next(gps.latitude, gps.longitude, gps.bearingDeg), kind)
    light_m = fsd_out.light_stop_line_m if fsd_out is not None and self.fsd.enabled else float('inf')
    out = self.stop_signs.update(v_ego, a_prev, self.seen_signs, self.seen_signs_age, path, sm['carState'].gasPressed, engaged, light_m,
                                 self.crossing_traffic.coming)
    self.fsd.notice = self.stop_signs.advisory
    return out

  def update_crossing_traffic(self, sm, object_tracks, v_ego, a_planned, engaged):
    """Upper limit on acceleration, and whether to stay stopped."""
    model, CS = sm['modelV2'], sm['carState']
    age_s = 0.0
    if object_tracks is not None:
      age_s = max(0.0, (sm.logMonoTime['modelV2'] - sm.logMonoTime['helioraObjectTracks']) * 1e-9 + object_tracks.frameAgeMs * 1e-3)
    turn, light = self.fsd.junction(sm)
    lead = sm['radarState'].leadOne
    yaw_rate = model.orientationRate.z[0] if len(model.orientationRate.z) else 0.0
    out = self.crossing_traffic.update(object_tracks, age_s, v_ego, yaw_rate, model.position.x, model.position.y, turn, light,
                                       lead.dRel if lead.present else float('inf'), a_planned, CS.gasPressed, engaged and self.CP.openpilotLongitudinalControl)
    self.fsd.notice = self.fsd.notice or self.crossing_traffic.advisory  # a stop sign comes first
    return out

  def update(self, sm):
    # refresh UAE params/limit about twice per second
    self.uae_params_frame += 1
    if self.uae_params_frame % 10 == 1:
      self.update_uae_params()

    v_ego = sm['carState'].vEgo
    personality = sm['selfdriveState'].personality
    v_cruise_kph = min(sm['carState'].vCruise, V_CRUISE_MAX)
    # Heliora UAE: optional cap at posted speed limit + user offset (default offset 0)
    v_cruise_kph = apply_speed_limit_cap(v_cruise_kph, self.uae_speed_limit_kph, self.uae_sl_offset_kph, self.uae_sl_control)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS
    speed_limit_mps = getattr(self, "speed_limit_mps", None)
    if speed_limit_mps is not None and speed_limit_mps > 0.0:
      # Tesla/UAE limit may only lower cruise, never raise it
      v_cruise = min(v_cruise, float(speed_limit_mps))
    try:
      fsd_out = self.fsd.update(sm)
    except Exception:
      cloudlog.exception("Heliora FSD overlay failed")
      fsd_out = None
    if fsd_out is not None and self.fsd.enabled and fsd_out.v_cap_ms < v_cruise:
      v_cruise = fsd_out.v_cap_ms
    a_cruise_min = A_CRUISE_MIN
    roadworks_cap = self.road_obstacles.speed_cap(v_cruise)
    if roadworks_cap < v_cruise:
      v_cruise, a_cruise_min = roadworks_cap, CAP_DECEL
    if sm['controlsState'].forceDecel:
      v_cruise = 0.0
      a_cruise_min = A_FORCE_DECEL_MIN

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off

    # Reset current state when not engaged, or user is controlling the speed
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['selfdriveState'].enabled
    # PCM cruise speed may be updated a few cycles later, check if initialized
    v_cruise_initialized = sm['carState'].vCruise != V_CRUISE_UNSET
    reset_state = reset_state or not v_cruise_initialized

    if reset_state:
      self.v_desired_filter.x = v_ego
      self.output_a_target = np.clip(sm['carState'].aEgo, ACCEL_MIN, ACCEL_MAX)
      self.a_cruise = self.output_a_target
      self.accel_boost.reset()
      self.curve_speed.reset()
      self.early_brake.reset()
      self.crossing_users.reset()
      self.road_obstacles.reset()
      for check in self.lead_checks:
        check.reset()
      self.standstill_hold.reset()
      self.heliora_long_safety.reset()
      self.speed_bumps.reset()
      self.free_road.reset()
      self.early_roadworks.reset()

    self.heliora_long_safety.refresh_param(self._heliora_params)
    self.mpc.heliora_long_safety_enabled = self.heliora_long_safety.enabled

    # Prevent divergence, smooth in current v_ego
    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # No change cost when user is controlling the speed, or when standstill
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    self.mpc.set_weights(prev_accel_constraint, personality=personality)
    extra_lead = getattr(self, "extra_lead", None)
    radar_leads = (sm['radarState'].leadOne, sm['radarState'].leadTwo)
    accel_too_high = tuple(check.update(lead) for check, lead in zip(self.lead_checks, radar_leads, strict=True))
    rear_cross_decel = getattr(self, "rear_cross_decel", 0.0)
    object_tracks = None
    try:
      if 'helioraObjectTracks' in sm.data and sm.seen.get('helioraObjectTracks', False):
        # The detector may stop without an alert, and its last pedestrian would then stay in the road.
        age_s = (sm.logMonoTime['modelV2'] - sm.logMonoTime['helioraObjectTracks']) * 1e-9
        if age_s < OBJECT_TRACKS_MAX_AGE_S:
          object_tracks = sm['helioraObjectTracks']
    except Exception:
      object_tracks = None
    path = sm['modelV2'].position
    crossing = self.crossing_users.update(object_tracks, v_ego, path.x, path.y)
    self.road_obstacles.early = self.early_roadworks_enabled and not reset_state and not sm['carState'].gasPressed
    self.road_obstacles.update(object_tracks, v_ego, path.x, path.y)
    obstacle_leads = [Lead(max(0.0, self.road_obstacles.ahead(o)), 0.0, 0.0) for o in self.road_obstacles.in_way]
    mpc_extra_leads = (*crossing, *obstacle_leads)
    if self.CP.openpilotLongitudinalControl:
      self.mpc.set_cur_state(self.v_desired_filter.x, self.output_a_target)
      self.mpc.update(sm['modelV2'], sm['radarState'], personality=personality, extra_lead=extra_lead,
                      leads_accel_too_high=accel_too_high, extra_leads=mpc_extra_leads)
    else:
      self.mpc.set_cur_state(v_ego, sm['carState'].aEgo)
      self.mpc.update(None, sm['radarState'], personality=personality, extra_lead=extra_lead,
                      leads_accel_too_high=accel_too_high, extra_leads=mpc_extra_leads)

    self.v_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC[:-1], self.mpc.j_solution)

    # TODO counter is only needed because radar is glitchy, remove once radar is gone
    self.fcw = self.mpc.crash_cnt > 2 and not sm['carState'].standstill
    if self.fcw:
      cloudlog.info("FCW triggered")

    # Save starting point for next iteration
    a_prev = self.output_a_target

    action_t =  self.CP.longitudinalActuatorDelay + DT_MDL
    output_a_target_mpc = get_accel_from_plan(self.v_desired_trajectory, self.a_desired_trajectory, CONTROL_N_T_IDX,
                                              action_t=action_t)
    checked_leads = [Lead(lead.dRel, lead.vLead, lead.aLeadK - too_high, lead.present) for lead, too_high in zip(radar_leads, accel_too_high, strict=True)]
    leads = present_leads(*checked_leads, extra_lead, *crossing)
    if crossing:
      # Normal braking goes through openpilot's MPC above; keep an emergency path for imminent collisions.
      need = max(required_decel(v_ego, lead.dRel, lead.vLead, 0.0, CROSSING_MARGIN) for lead in crossing)
      if need > CROSSING_EMERGENCY_DECEL:
        output_a_target_mpc = min(output_a_target_mpc, -need)
      elif v_ego < 1.0 and min(lead.dRel for lead in crossing) < CROSSING_WAIT_DIST:
        output_a_target_mpc = min(output_a_target_mpc, -CROSSING_MIN_DECEL)  # let them pass before driving off
    output_a_target_mpc = min(output_a_target_mpc, self.road_obstacles.accel(v_ego))
    for lead, hardest in self.crossing_users.maybe:
      need = required_decel(v_ego, lead.dRel, lead.vLead, 0.0, CROSSING_MARGIN)
      if need > CROSSING_MIN_DECEL:
        output_a_target_mpc = min(output_a_target_mpc, -min(need, hardest))
    output_a_target_mpc = min(output_a_target_mpc, self.early_brake.update(v_ego, leads, a_prev))
    output_should_stop_mpc = should_stop(v_ego, output_a_target_mpc)
    curve_offset = self.curve_speed.update(sm['modelV2'], sm['vehicleParameters'].roll, conservative=self.uae_curve_slowdown)
    output_a_target_e2e = sm['modelV2'].action.desiredAcceleration + curve_offset
    output_should_stop_e2e = sm['modelV2'].action.shouldStop

    self.a_cruise = get_cruise_accel(v_cruise, self.v_desired_filter.x, self.a_cruise, self.output_a_target, self.dt, a_cruise_min)
    cruise_should_stop = should_stop(v_ego, self.a_cruise)

    output_a_target_e2e = self.accel_boost.update(sm, output_a_target_e2e, curve_offset)

    candidates = [(output_a_target_mpc, self.mpc.source, output_should_stop_mpc),
                  (self.a_cruise, LongitudinalPlanSource.cruise, cruise_should_stop),
                  (output_a_target_e2e, LongitudinalPlanSource.e2e, output_should_stop_e2e)]

    # Only lowers the acceleration, so every stronger reason to brake still wins
    path = sm['modelV2'].position
    path_xy = (np.array(path.x), np.array(path.y))
    a_bump = self.speed_bumps.update(v_ego, a_prev, self.seen_bumps, self.seen_bumps_age, path_xy, sm['carState'].gasPressed)
    candidates.append((a_bump, LongitudinalPlanSource.cruise, False))
    a_stop_sign, hold_at_sign = self.update_stop_signs(sm, v_ego, a_prev, path_xy, not reset_state, fsd_out)
    candidates.append((a_stop_sign, LongitudinalPlanSource.cruise, hold_at_sign))
    a_free_road = self.free_road.update(sm['modelV2'], v_ego, sm['carState'].gasPressed)
    candidates.append((a_free_road, LongitudinalPlanSource.cruise, self.free_road.should_stop))

    a_crossing, wait = self.update_crossing_traffic(sm, object_tracks, v_ego, min(a for a, _, _ in candidates), not reset_state)
    candidates.append((a_crossing, LongitudinalPlanSource.cruise, wait))

    if self.early_roadworks_enabled or self.early_roadworks.a != float('inf'):
      active = self.early_roadworks_enabled and not reset_state and not sm['carState'].gasPressed
      a_roadworks = self.early_roadworks.update(self.road_obstacles, v_ego, active)
      candidates.append((a_roadworks, LongitudinalPlanSource.cruise, False))

    output_a_target, self.mpc.source, _ = min(candidates, key=lambda c: c[0])
    if rear_cross_decel < 0.0:
      # Rear-cross awareness may only add braking, never raise accel above stock
      output_a_target = min(output_a_target, rear_cross_decel)
    # The model and the driver-unresponsive slowdown can see hazards that are not leads, so take their word on urgency
    urgency = max(lead_urgency(v_ego, leads), -self.a_cruise, -output_a_target_e2e, -rear_cross_decel, -a_crossing)
    if self.mpc.crash_cnt > 0:
      urgency = float('inf')
    if not reset_state:
      output_a_target = self.brake_jerk_limiter.update(output_a_target, a_prev, v_ego, urgency)
    self.output_should_stop = any(should_stop for _, _, should_stop in candidates)
    self.output_a_target = np.clip(output_a_target, ACCEL_MIN, ACCEL_MAX)

    cs = sm['carState']
    self.heliora_long_safety.das_aeb = bool(getattr(cs, "stockAeb", False))
    self.heliora_long_safety.das_fcw = bool(getattr(cs, "stockFcw", False))
    safety = self.heliora_long_safety.apply_radar(
      v_ego, self.output_a_target, sm['radarState'], object_tracks={"available": True, "tracks": self.crossing_users.users},
      measured_leads=present_leads(*checked_leads),
    )
    if self.heliora_long_safety.enabled:
      # The overlay may only add braking
      self.output_a_target = min(float(self.output_a_target), float(safety.a_target))
      if safety.fcw and not sm['carState'].standstill:
        self.fcw = True
      if safety.emergency:
        self.output_should_stop = self.output_should_stop or should_stop(v_ego, self.output_a_target)

    # Heliora FSD overlay: more conservative of stock plan and FSD, Tesla-clipped
    if fsd_out is not None and self.fsd.enabled:
      a_fsd, stop_fsd = apply_longitudinal(float(self.output_a_target), bool(self.output_should_stop), fsd_out)
      self.output_a_target = float(np.clip(clip_accel(a_fsd), ACCEL_MIN, ACCEL_MAX))
      self.output_should_stop = stop_fsd

    # Last, so that it holds a stop from any source, and only once
    self.output_should_stop = self.standstill_hold.update(self.output_should_stop, sm['carState'].standstill, sm['radarState'].leadOne)

    self.v_desired_filter.x = self.v_desired_filter.x + self.dt * (self.output_a_target + a_prev) / 2.0

  def publish(self, sm, pm):
    plan_send = messaging.new_message('longitudinalPlan')

    plan_send.valid = sm.all_checks()

    longitudinalPlan = plan_send.longitudinalPlan
    longitudinalPlan.modelMonoTime = sm.logMonoTime['modelV2']
    longitudinalPlan.processingDelay = (plan_send.logMonoTime - sm.logMonoTime['modelV2']) / 1e9
    longitudinalPlan.solverExecutionTime = self.mpc.solve_time

    longitudinalPlan.speeds = self.v_desired_trajectory.tolist()
    longitudinalPlan.accels = self.a_desired_trajectory.tolist()
    longitudinalPlan.jerks = self.j_desired_trajectory.tolist()

    longitudinalPlan.hasLead = sm['radarState'].leadOne.present or sm['radarState'].leadTwo.present
    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    longitudinalPlan.aTarget = float(self.output_a_target)
    longitudinalPlan.shouldStop = bool(self.output_should_stop)
    longitudinalPlan.allowBrake = True

    pm.send('longitudinalPlan', plan_send)
