"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in this directory for more details.

sunnypilot's lane_turn_desire.py without its params. Heliora added that a lane on the side of the indicator stops a turn:
in slow traffic, that indicator means a lane change.
"""
from openpilot.common.constants import CV

LANE_TURN_SPEED = 20 * CV.MPH_TO_MS
TURN_REPULSE_FRAMES = 98


class LaneTurnController:
  def __init__(self) -> None:
    self.turn_frames = 0

  def update(self, enabled: bool, left_blocked: bool, right_blocked: bool, left_blinker: bool, right_blinker: bool, v_ego: float) -> str:
    """turnLeft, turnRight or none. The driving model acts on a new request, so a long one is repeated."""
    direction = "none"
    if enabled and v_ego < LANE_TURN_SPEED:
      if left_blinker and not right_blinker and not left_blocked:
        direction = "turnLeft"
      elif right_blinker and not left_blinker and not right_blocked:
        direction = "turnRight"
    self.turn_frames = self.turn_frames + 1 if direction != "none" else 0
    return direction if self.turn_frames % TURN_REPULSE_FRAMES else "none"
