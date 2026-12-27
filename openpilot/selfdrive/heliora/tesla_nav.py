"""Decode Tesla UI/DAS navigation frames from raw CAN.

Public Model 3/Y maps place UI_driverAssistMapData (0x238) on Chassis CAN.
The stock comma Tesla harness sees Party (bus 0) and Autopilot-party (bus 2).
This reader accepts 0x238 on any bus panda delivers, so a future gateway
forward or harness variant still works. Missing frames fall back to Mapbox /
the offline OSM graph.

DAS_bodyControls (0x3E9) carries DAS_turnIndicatorRequest. The public Tesla
Model Y fingerprint shows 0x3E9 on autopilot-party, but panda TX does not
allow that address. Heliora only reads it.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

UI_MAP_ADDR = 0x238
DAS_BODY_ADDR = 0x3E9
DAS_STATUS_ADDR = 0x39B

# tesla_can.dbc VAL_ 568 UI_mapSpeedLimit
_MAP_SPEED_KPH = {
  0: 0.0, 1: 5.0, 2: 7.0, 3: 10.0, 4: 15.0, 5: 20.0, 6: 25.0, 7: 30.0,
  8: 35.0, 9: 40.0, 10: 45.0, 11: 50.0, 12: 55.0, 13: 60.0, 14: 65.0,
  15: 70.0, 16: 75.0, 17: 80.0, 18: 85.0, 19: 90.0, 20: 95.0, 21: 100.0,
  22: 105.0, 23: 110.0, 24: 115.0, 25: 120.0, 26: 130.0, 27: 140.0,
  28: 150.0, 29: 160.0, 30: 0.0, 31: 0.0,
}


def _bits(data: bytes, start: int, length: int) -> int:
  val = 0
  for i in range(length):
    bit = start + i
    if bit // 8 >= len(data):
      break
    if data[bit // 8] & (1 << (bit % 8)):
      val |= 1 << i
  return val


@dataclass
class TeslaNavState:
  seen_map: bool = False
  nav_route_active: bool = False
  next_branch_m: float = float("inf")
  next_left_offramp: bool = False
  next_right_offramp: bool = False
  road_class: int = 0
  controlled_access: bool = False
  map_speed_limit_kph: float = 0.0
  in_tunnel: bool = False
  street_count: int = 0
  das_autopilot_state: int = 0
  das_active_nav: bool = False
  das_turn_request: int = 0
  das_turn_reason: int = 0
  source_bus: int = -1

  @property
  def usable(self) -> bool:
    return self.seen_map and (self.nav_route_active or self.next_branch_m < 300.0)


def decode_ui_driver_assist_map(data: bytes) -> TeslaNavState:
  st = TeslaNavState(seen_map=True)
  if len(data) < 6:
    return st
  st.road_class = _bits(data, 3, 3)
  units_kph = _bits(data, 7, 1) == 1
  raw_lim = _bits(data, 8, 5)
  lim = _MAP_SPEED_KPH.get(raw_lim, 0.0)
  if lim > 0.0 and not units_kph:
    lim *= 1.609344
  st.map_speed_limit_kph = lim
  st.street_count = _bits(data, 26, 2)
  st.nav_route_active = _bits(data, 29, 1) == 1
  raw_dist = _bits(data, 32, 5)
  st.next_branch_m = float("inf") if raw_dist >= 31 else float(raw_dist * 10)
  st.controlled_access = _bits(data, 37, 1) == 1
  st.next_left_offramp = _bits(data, 38, 1) == 1
  st.next_right_offramp = _bits(data, 39, 1) == 1
  # UI_inTunnel is on Model S/X maps; Model 3/Y public DBC uses controlledAccess.
  st.in_tunnel = False
  return st


def decode_das_body_controls(data: bytes, st: TeslaNavState) -> None:
  if len(data) < 3:
    return
  st.das_turn_request = _bits(data, 8, 2)
  st.das_turn_reason = _bits(data, 17, 4)


def decode_das_status_ap(data: bytes, st: TeslaNavState) -> None:
  if not data:
    return
  st.das_autopilot_state = data[0] & 0x0F
  st.das_active_nav = st.das_autopilot_state == 5  # ACTIVE_NAV


def update_from_can(can_list: Iterable, prev: TeslaNavState | None = None) -> TeslaNavState:
  st = prev if prev is not None else TeslaNavState()
  for item in can_list:
    # CanData or (addr, dat, src) or capnp-like
    if hasattr(item, "address"):
      addr, dat, src = int(item.address), bytes(item.dat), int(getattr(item, "src", 0))
    elif isinstance(item, (list, tuple)) and len(item) >= 3:
      addr, dat, src = int(item[0]), bytes(item[1]), int(item[2])
    else:
      continue
    if addr == UI_MAP_ADDR and len(dat) >= 6:
      decoded = decode_ui_driver_assist_map(dat)
      decoded.das_autopilot_state = st.das_autopilot_state
      decoded.das_active_nav = st.das_active_nav
      decoded.das_turn_request = st.das_turn_request
      decoded.das_turn_reason = st.das_turn_reason
      decoded.source_bus = src
      st = decoded
    elif addr == DAS_BODY_ADDR:
      decode_das_body_controls(dat, st)
    elif addr == DAS_STATUS_ADDR:
      decode_das_status_ap(dat, st)
  return st


def tesla_nav_desire(st: TeslaNavState) -> tuple[str, float, str]:
  """Return (desire, distance_m, maneuver_type) from Tesla screen nav."""
  if not st.usable:
    return "none", float("inf"), ""
  dist = st.next_branch_m
  if st.next_right_offramp and not st.next_left_offramp:
    return "turnRight", dist, "off ramp"
  if st.next_left_offramp and not st.next_right_offramp:
    return "turnLeft", dist, "off ramp"
  if st.street_count >= 2:
    if st.next_right_offramp:
      return "keepRight", dist, "fork"
    if st.next_left_offramp:
      return "keepLeft", dist, "fork"
    return "keepRight", dist, "fork"
  if st.nav_route_active:
    return "none", dist, "continue"
  return "none", float("inf"), ""
