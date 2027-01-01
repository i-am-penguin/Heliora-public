"""Which Heliora features can't act on this car right now, and why. For the parked check and the settings screen."""
from __future__ import annotations

from collections.abc import Callable, Iterable

from opendbc.can.parser import CANParser

from openpilot.selfdrive.heliora import vision_runtime
from openpilot.selfdrive.heliora.light_vision import CUTTER_PATH

AUTOPILOT_BUS = 2
MESSAGES = {"DAS_road": 0x25D, "DAS_status2": 0x389, "DAS_status": 0x39B, "DAS_bodyControls": 0x3E9}
UI_MAP_ADDR = 0x238  # on any bus

SPEED_FEATURES = "stopping for red lights, stop signs, people and speed bumps, keeping to the speed limit, and slowing for curves and roundabouts"
SPEED_CONTROL_OFF = f"Speed control is off, so Heliora only steers and Tesla's cruise control sets the speed. These don't work: {SPEED_FEATURES}."
SPEED_CONTROL_STEP = "To turn it on, open Settings, Developer, alpha longitudinal, and read its warning about automatic emergency braking first."

# DAS_status2 on the HW4 cars whose drives are public: these fields never leave their "not available" value
LONG_COLLISION_UNAVAILABLE = 15
FORWARD_COLLISION_UNAVAILABLE = 3


def missing_features(speed_control: bool, frames: Iterable[tuple[int, bytes, int]], enabled: Callable[[str], bool],
                     onnxruntime: bool | None = None) -> list[str]:
  """
  One line for each feature that can't act. frames: a few seconds of (address, data, bus) from the car.
  enabled: whether an option is on, since a feature that is off needs no explanation.
  """
  parser = CANParser("tesla_model3_party", [(name, 0) for name in MESSAGES], AUTOPILOT_BUS)
  seen: set[int] = set()
  nav = False
  for address, data, bus in frames:
    nav = nav or address == UI_MAP_ADDR
    if bus == AUTOPILOT_BUS and address in MESSAGES.values():
      seen.add(address)
      parser.update([(1, [(address, bytes(data), bus)])])

  lines = [] if speed_control else [f"{SPEED_CONTROL_OFF} {SPEED_CONTROL_STEP}"]
  if MESSAGES["DAS_road"] not in seen:
    lines.append("Tesla's traffic light color and stop line: the car doesn't send them. Red lights are left to the driving model.")
  status2 = parser.vl["DAS_status2"]
  if MESSAGES["DAS_status2"] not in seen or int(status2["DAS_longCollisionWarning"]) == LONG_COLLISION_UNAVAILABLE:
    lines.append("Tesla's stop sign and crossing traffic warnings: the car doesn't send them.")
  if MESSAGES["DAS_status"] not in seen:
    lines.append("Tesla's blind spot warnings and speed limit: the car doesn't send them. Lane changes then rely on you alone.")
  elif int(parser.vl["DAS_status"]["DAS_forwardCollisionWarning"]) == FORWARD_COLLISION_UNAVAILABLE:
    lines.append("Tesla's forward collision warning: the car doesn't send it.")
  if MESSAGES["DAS_bodyControls"] not in seen:
    lines.append("Slowing down in rain: the car doesn't send the wiper speed.")
  if enabled("HelioraTeslaNav") and not nav:
    lines.append("The route on Tesla's screen: the car doesn't send it to the comma. Set the destination in comma connect instead.")
  if not (vision_runtime.available() if onnxruntime is None else onnxruntime):
    lines += [f"{name}: onnxruntime, which it needs, does not load."
              for option, name in (("HelioraVisionLights", "Camera traffic light comparison"),
                                   ("HelioraUAESignDetector", "Camera road sign detector"),
                                   ("HelioraObjectDetector", "Road object detector"),
                                   ("HelioraStopSigns", "Stop sign detector"),
                                   ("HelioraSpeedBumps", "Speed bump detector"),
                                   ("HelioraKeepRight", "Keeping right without lane lines"),
                                   ("HelioraMultiCam", "Side camera object detector"),
                                   ("HelioraFSDEmergency", "Listening for sirens")) if enabled(option)]
  elif enabled("HelioraVisionLights") and not CUTTER_PATH.exists():
    lines.append("Camera traffic light comparison: its models are left out of this version. It only records what it sees and never brakes.")
  return lines
