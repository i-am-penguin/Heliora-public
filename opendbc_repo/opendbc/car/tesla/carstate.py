import copy
from opendbc.can import CANDefine, CANParser
from opendbc.car import Bus, structs
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.interfaces import CarStateBase
from opendbc.car.tesla.values import DBC, CANBUS, GEAR_MAP, STEER_THRESHOLD, TeslaFlags

WIPER_RAIN_SPEED = 4  # of 14
WIPER_RAIN_FRAMES = 1000  # 10 s


class CarState(CarStateBase):
  def __init__(self, CP):
    super().__init__(CP)
    self.can_define = CANDefine(DBC[CP.carFingerprint][Bus.party])
    self.shifter_values = self.can_define.dv["DI_systemStatus"]["DI_gear"]

    self.autopark = False
    self.autopark_prev = False
    self.cruise_enabled_prev = False

    self.hands_on_level = 0
    self.das_control = None

    # Heliora UAE: Tesla speed limit decoded from DAS_status (km/h, 0 = unknown). Read by card.
    self.speed_limit_kph = 0.0
    # Heliora FSD: DAS_road vision + DAS_bodyControls wipers (RX only; published by card).
    self.traffic_light = 0
    self.stop_line_m = 0.0
    self.wipers_active = False
    self.rain_frames = 0
    self.das_alc_state = 0
    self.summon_available = False
    self.autopark_ready = False
    self.das_fcw = False
    self.das_side_left = False
    self.das_side_right = False
    self.das_cross_left = False
    self.das_cross_right = False
    self.das_long_warning = 0
    self.das_acc_report = 0
    self.das_stop_sign = False
    self.das_traffic_light_ahead = False
    self.stalk_left = False
    self.stalk_right = False
    # Heliora laneless CAN cues (DAS_status / DAS_status2 / DAS_road). Python-only; not on CarState capnp.
    self.das_lane_departure = 0
    self.das_pp_offset_m = float("nan")
    self.das_stop_line_dist_m = float("nan")

  def update_autopark_state(self, autopark_state: str, cruise_enabled: bool):
    autopark_now = autopark_state in ("ACTIVE", "COMPLETE", "SELFPARK_STARTED")
    if autopark_now and not self.autopark_prev and not self.cruise_enabled_prev:
      self.autopark = True
    if not autopark_now:
      self.autopark = False
    self.autopark_prev = autopark_now
    self.cruise_enabled_prev = cruise_enabled

  def update(self, can_parsers) -> structs.CarState:
    cp_party = can_parsers[Bus.party]
    cp_ap_party = can_parsers[Bus.ap_party]
    ret = structs.CarState()

    # Vehicle speed
    ret.vEgoRaw = cp_party.vl["DI_speed"]["DI_vehicleSpeed"] * CV.KPH_TO_MS
    ret.vEgo, ret.aEgo = self.update_speed_kf(ret.vEgoRaw)

    # Gas pedal
    ret.gasPressed = cp_party.vl["DI_systemStatus"]["DI_accelPedalPos"] > 0

    # Brake pedal
    ret.brakePressed = cp_party.vl["ESP_status"]["ESP_driverBrakeApply"] == 2

    # Steering wheel
    epas_status = cp_party.vl["EPAS3S_sysStatus"]
    self.hands_on_level = epas_status["EPAS3S_handsOnLevel"]
    ret.steeringAngleDeg = -epas_status["EPAS3S_internalSAS"]
    ret.steeringRateDeg = -cp_ap_party.vl["SCCM_steeringAngleSensor"]["SCCM_steeringAngleSpeed"]
    ret.steeringTorque = -epas_status["EPAS3S_torsionBarTorque"]

    # stock handsOnLevel uses >0.5 for 0.25s, but is too slow
    ret.steeringPressed = self.update_steering_pressed(abs(ret.steeringTorque) > STEER_THRESHOLD, 5)

    eac_status = self.can_define.dv["EPAS3S_sysStatus"]["EPAS3S_eacStatus"].get(int(epas_status["EPAS3S_eacStatus"]), None)
    ret.steerFaultPermanent = eac_status == "EAC_FAULT"
    ret.steerFaultTemporary = eac_status == "EAC_INHIBITED"

    # FSD disengages using union of handsOnLevel (slow overrides) and high angle rate faults (fast overrides, high speed)
    eac_error_code = self.can_define.dv["EPAS3S_sysStatus"]["EPAS3S_eacErrorCode"].get(int(epas_status["EPAS3S_eacErrorCode"]), None)
    ret.steeringDisengage = self.hands_on_level >= 3 or (eac_status == "EAC_INHIBITED" and
                                                         eac_error_code == "EAC_ERROR_HIGH_ANGLE_RATE_SAFETY")

    # Cruise state
    cruise_state = self.can_define.dv["DI_state"]["DI_cruiseState"].get(int(cp_party.vl["DI_state"]["DI_cruiseState"]), None)
    speed_units = self.can_define.dv["DI_state"]["DI_speedUnits"].get(int(cp_party.vl["DI_state"]["DI_speedUnits"]), None)

    autopark_state = self.can_define.dv["DI_state"]["DI_autoparkState"].get(int(cp_party.vl["DI_state"]["DI_autoparkState"]), None)
    cruise_enabled = cruise_state in ("ENABLED", "STANDSTILL", "OVERRIDE", "PRE_FAULT", "PRE_CANCEL")
    self.update_autopark_state(autopark_state, cruise_enabled)

    # Match panda safety cruise engaged logic
    ret.cruiseState.enabled = cruise_enabled and not self.autopark
    if speed_units == "KPH":
      ret.cruiseState.speed = max(cp_party.vl["DI_state"]["DI_digitalSpeed"] * CV.KPH_TO_MS, 1e-3)
    elif speed_units == "MPH":
      ret.cruiseState.speed = max(cp_party.vl["DI_state"]["DI_digitalSpeed"] * CV.MPH_TO_MS, 1e-3)
    ret.cruiseState.available = cruise_state == "STANDBY" or ret.cruiseState.enabled
    ret.cruiseState.standstill = False  # This needs to be false, since we can resume from stop without sending anything special
    ret.standstill = cp_party.vl["ESP_B"]["ESP_vehicleStandstillSts"] == 1
    ret.accFaulted = cruise_state == "FAULT"

    # Gear
    ret.gearShifter = GEAR_MAP[self.can_define.dv["DI_systemStatus"]["DI_gear"].get(int(cp_party.vl["DI_systemStatus"]["DI_gear"]), "DI_GEAR_INVALID")]

    # Doors
    ret.doorOpen = cp_party.vl["UI_warning"]["anyDoorOpen"] == 1

    # Blinkers
    ret.leftBlinker = cp_party.vl["UI_warning"]["leftBlinkerBlinking"] in (1, 2)
    ret.rightBlinker = cp_party.vl["UI_warning"]["rightBlinkerBlinking"] in (1, 2)

    # Seatbelt
    ret.seatbeltUnlatched = cp_party.vl["UI_warning"]["buckleStatus"] != 1

    # Heliora UAE: speed limit recognized by the car (fused map+vision, fallback vision-only).
    # DAS_status.DAS_fusedSpeedLimit / DAS_visionOnlySpeedLimit: physical value (factor 5) in the
    # car's display units; 0 = UNKNOWN_SNA, 155 = NONE. Decoding mirrors selfdrive/heliora/uae.py.
    try:
      das_status = cp_ap_party.vl["DAS_status"]
      units_kph = None if speed_units is None else (speed_units == "KPH")
      lim = 0.0
      for raw in (float(das_status["DAS_fusedSpeedLimit"]), float(das_status["DAS_visionOnlySpeedLimit"])):
        if 5.0 <= raw < 155.0:
          lim = raw
          break
      if lim > 0.0 and units_kph is False:
        lim *= 1.609344
      self.speed_limit_kph = float(lim)
    except (KeyError, TypeError, ValueError):
      self.speed_limit_kph = 0.0

    # Blindspot
    ret.leftBlindspot = cp_ap_party.vl["DAS_status"]["DAS_blindSpotRearLeft"] != 0
    ret.rightBlindspot = cp_ap_party.vl["DAS_status"]["DAS_blindSpotRearRight"] != 0

    # Heliora FSD: extra DAS / UI RX (never used to TX gear, park, hazards, or blinkers)
    try:
      das_status = cp_ap_party.vl["DAS_status"]
      self.das_alc_state = int(das_status.get("DAS_autoLaneChangeState", 0) or 0)
      self.summon_available = int(das_status.get("DAS_summonAvailable", 0) or 0) != 0
      self.autopark_ready = int(das_status.get("DAS_autoparkReady", 0) or 0) != 0
      scw = int(das_status.get("DAS_sideCollisionWarning", 0) or 0)
      self.das_side_left = scw in (1, 3)
      self.das_side_right = scw in (2, 3)
      self.das_fcw = int(das_status.get("DAS_forwardCollisionWarning", 0) or 0) == 1
    except (KeyError, TypeError, ValueError):
      pass
    try:
      self._optional_can(cp_ap_party, "DAS_status2")
      long_w = int(cp_ap_party.vl["DAS_status2"].get("DAS_longCollisionWarning", 0) or 0)
      self.das_long_warning = long_w
      # MCVL / MCVL2 and MCVR / MCVR2: Tesla DAS moving-cross-vehicle warnings
      self.das_cross_left = long_w in (8, 9)
      self.das_cross_right = long_w in (10, 11)
      acc_report = int(cp_ap_party.vl["DAS_status2"].get("DAS_ACC_report", 0) or 0)
      self.das_acc_report = acc_report
      # tesla_model3_party.dbc: LCW 4 = STOPSIGN_STOPLINE, 5 = TFL_STOPLINE
      # DAS_ACC_report 6 = STOP_SIGN, 7 = TRAFFIC_LIGHT
      self.das_stop_sign = long_w == 4 or acc_report == 6
      self.das_traffic_light_ahead = long_w == 5 or acc_report == 7
    except (KeyError, TypeError, ValueError):
      self.das_cross_left = False
      self.das_cross_right = False
    try:
      # Optional on older replay logs. Missing stalk frames must not invalidate CarState.
      if "SCCM_leftStalk" not in cp_party.message_states and 0x249 not in cp_party.message_states:
        cp_party._add_message("SCCM_leftStalk")
      stalk_state = cp_party.message_states.get(0x249)
      if stalk_state is not None:
        stalk_state.ignore_alive = True
      if stalk_state is not None and stalk_state.timestamps:
        stalk = int(cp_party.vl["SCCM_leftStalk"]["SCCM_turnIndicatorStalkStatus"])
        # 1 UP_1 / 2 UP_2 = right on LHD Tesla; 3 DOWN_1 / 4 DOWN_2 = left
        self.stalk_right = stalk in (1, 2)
        self.stalk_left = stalk in (3, 4)
    except (KeyError, TypeError, ValueError, RuntimeError):
      pass
    try:
      self._optional_can(cp_ap_party, "DAS_road")
      das_road = cp_ap_party.vl["DAS_road"]
      self.traffic_light = int(das_road.get("DAS_trafficLightColor", 0) or 0)
      self.stop_line_m = float(das_road.get("DAS_stopLineDist", 0.0) or 0.0)
    except (KeyError, TypeError, ValueError):
      self.traffic_light = 0
      self.stop_line_m = 0.0
    # Tesla's own request for the wipers in Auto, 0 = off and 15 = invalid. UI_warning.wiperSettings is not usable: it reads
    # 177 in dry weather on every HW4 log we have. Drizzle and single wipes stay below WIPER_RAIN_SPEED.
    try:
      self._optional_can(cp_ap_party, "DAS_bodyControls")
      raining = WIPER_RAIN_SPEED <= int(cp_ap_party.vl["DAS_bodyControls"]["DAS_wiperSpeed"]) < 15
      self.rain_frames = min(WIPER_RAIN_FRAMES, self.rain_frames + 1) if raining else max(0, self.rain_frames - 1)
    except (KeyError, TypeError, ValueError):
      self.rain_frames = 0
    if self.rain_frames in (0, WIPER_RAIN_FRAMES):
      self.wipers_active = self.rain_frames > 0
    # Laneless cues: LDW, path-planner offset, DAS_road (0x25D) stop line / lights.
    try:
      self.das_lane_departure = int(cp_ap_party.vl["DAS_status"]["DAS_laneDepartureWarning"])
    except (KeyError, TypeError, ValueError):
      self.das_lane_departure = 0
    try:
      self._optional_can(cp_ap_party, "DAS_status2")
      self.das_pp_offset_m = float(cp_ap_party.vl["DAS_status2"]["DAS_ppOffsetDesiredRamp"])
    except (KeyError, TypeError, ValueError):
      self.das_pp_offset_m = float("nan")
    try:
      self._optional_can(cp_ap_party, "DAS_road")
      self.das_stop_line_dist_m = float(cp_ap_party.vl["DAS_road"]["DAS_stopLineDist"])
    except (KeyError, TypeError, ValueError):
      self.das_stop_line_dist_m = float("nan")

    # AEB
    ret.stockAeb = cp_ap_party.vl["DAS_control"]["DAS_aebEvent"] == 1
    # FCW is an extra longitudinal trigger. Stock AEB remains enabled in panda.
    try:
      self.stock_fcw = int(cp_ap_party.vl["DAS_status"]["DAS_forwardCollisionWarning"]) == 1
    except (KeyError, TypeError, ValueError):
      self.stock_fcw = False

    # LKAS
    ret.stockLkas = cp_ap_party.vl["DAS_steeringControl"]["DAS_steeringControlType"] == 2  # LANE_KEEP_ASSIST

    # Stock Autosteer should be off (includes FSD)
    # TODO: find for TESLA_MODEL_X and HW2.5 vehicles
    if not (self.CP.flags & TeslaFlags.MISSING_DAS_SETTINGS):
      ret.invalidLkasSetting = cp_ap_party.vl["DAS_settings"]["DAS_autosteerEnabled"] != 0

    # Buttons # ToDo: add Gap adjust button

    # Messages needed by carcontroller
    self.das_control = copy.copy(cp_ap_party.vl["DAS_control"])

    return ret

  @staticmethod
  def _optional_can(parser, name: str) -> None:
    """Keep optional Heliora RX messages from invalidating CarState when a log lacks them."""
    if name not in parser.vl:
      parser._add_message(name)
    msg = parser.dbc.name_to_msg.get(name)
    if msg is None:
      return
    state = parser.message_states.get(msg.address)
    if state is not None:
      state.ignore_alive = True

  @staticmethod
  def get_can_parsers(CP):
    return {
      Bus.party: CANParser(DBC[CP.carFingerprint][Bus.party], [], CANBUS.party),
      Bus.ap_party: CANParser(DBC[CP.carFingerprint][Bus.party], [], CANBUS.autopilot_party)
    }
