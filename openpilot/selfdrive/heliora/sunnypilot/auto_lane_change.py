"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in this directory for more details.

sunnypilot's auto_lane_change.py with its one second delay and its wait after a car in the blind spot, without its params.
"""
from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL

LANE_CHANGE_DELAY = 1.0
ONE_SECOND_DELAY = -1
EDGE_DELAY = -2


class AutoLaneChangeController:
  """Lets a lane change start from the indicator alone. One change per indicator."""

  def __init__(self, desire_helper):
    self.DH = desire_helper
    self.lane_change_wait_timer = 0.0
    self.prev_brake_pressed = False
    self.auto_lane_change_allowed = False
    self.prev_lane_change = False
    self.lane_change_blocked = False

  def reset(self) -> None:
    # Auto reset if parent state indicates we should
    if self.DH.lane_change_state == log.LaneChangeState.off and \
       self.DH.lane_change_direction == log.LaneChangeDirection.none:
      self.lane_change_wait_timer = 0.0
      self.prev_brake_pressed = False
      self.prev_lane_change = False

  def restart_timer(self) -> None:
    self.lane_change_wait_timer = 0.0

  def update_lane_change_timers(self, blindspot_detected: bool, edge_detected: bool) -> None:
    self.lane_change_wait_timer += DT_MDL
    if blindspot_detected:
      self.lane_change_wait_timer = LANE_CHANGE_DELAY + ONE_SECOND_DELAY
    if edge_detected:
      self.lane_change_wait_timer = min(self.lane_change_wait_timer, LANE_CHANGE_DELAY + EDGE_DELAY)

  def update_allowed(self) -> bool:
    if self.prev_brake_pressed or self.prev_lane_change:
      return False
    return self.lane_change_wait_timer > LANE_CHANGE_DELAY

  def update_lane_change(self, blindspot_detected: bool, edge_detected: bool, brake_pressed: bool,
                         torque_applied: bool = False) -> None:
    self.prev_brake_pressed = self.prev_brake_pressed or brake_pressed
    self.update_lane_change_timers(blindspot_detected, edge_detected)
    self.auto_lane_change_allowed = self.update_allowed()

    # BSM always blocks. Edge blocks auto mode but nudge can override.
    self.lane_change_blocked = blindspot_detected or (edge_detected and not torque_applied)

  def update_state(self) -> None:
    if self.DH.lane_change_state == log.LaneChangeState.laneChangeStarting:
      self.prev_lane_change = True
    self.reset()
