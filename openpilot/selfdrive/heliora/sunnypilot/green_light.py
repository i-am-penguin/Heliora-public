"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in this directory for more details.

Green light part of sunnypilot's e2e_alerts_helper.py, without its params and events.
"""
from openpilot.common.realtime import DT_MDL

GREEN_LIGHT_X_THRESHOLD = 30
TRIGGER_TIMER_THRESHOLD = 0.3


class GreenLightAlert:
  """Chimes once when the driver waits first in line and the driving model wants to drive on."""

  def __init__(self) -> None:
    self.frame = -1
    self.last_moving_frame = -1
    self.trigger_timer = 0
    self.armed = False
    self.consumed = False

  def update(self, sm) -> bool:
    CS = sm['carState']
    model_x = sm['modelV2'].position.x

    moving = not CS.standstill and CS.vEgo > 0.1
    if moving:
      self.last_moving_frame = self.frame
    recent_moving = self.last_moving_frame == -1 or (self.frame - self.last_moving_frame) * DT_MDL < 2.0
    allowed = not moving and not CS.gasPressed and not sm['carControl'].enabled and not recent_moving
    allowed = allowed and not sm['radarState'].leadOne.present
    self.frame += 1

    if self.armed and not self.consumed and len(model_x) and model_x[-1] > GREEN_LIGHT_X_THRESHOLD:
      self.trigger_timer += 1
    else:
      self.trigger_timer = 0

    alert = allowed and self.trigger_timer * DT_MDL > TRIGGER_TIMER_THRESHOLD
    self.armed = allowed
    self.consumed = allowed and (self.consumed or alert)
    return alert
