"""The parked check must name what can't work, and stay quiet about what does."""
import pytest

from opendbc.can.packer import CANPacker
from openpilot.selfdrive.heliora.feature_status import AUTOPILOT_BUS, UI_MAP_ADDR, missing_features

GOOD = {"DAS_road": {}, "DAS_status": {}, "DAS_status2": {}, "DAS_bodyControls": {}}


def report(speed_control=True, enabled=(), nav=False, onnxruntime=True, detector_compiled=False, bus=AUTOPILOT_BUS, **messages):
  packer = CANPacker("tesla_model3_party")
  values = {k: v for k, v in (GOOD | messages).items() if v is not None}
  frames = [packer.make_can_msg(name, bus, signals) for name, signals in values.items()] + ([(UI_MAP_ADDR, bytes(8), 1)] if nav else [])
  return missing_features(speed_control, frames, lambda key: key in enabled, onnxruntime, detector_compiled)


def test_nothing_missing():
  assert report() == []


def test_speed_control_off_names_the_features_and_the_warning():
  line, = report(speed_control=False)
  assert "only steers" in line and "red lights" in line and "alpha longitudinal" in line and "emergency braking" in line


@pytest.mark.parametrize("message, words", [("DAS_road", "traffic light"), ("DAS_status", "blind spot"), ("DAS_status2", "stop sign"),
                                            ("DAS_bodyControls", "rain")])
def test_a_message_that_never_comes(message, words):
  line, = report(**{message: None})
  assert words in line


def test_fields_the_car_marks_as_not_available():
  """What every public drive of an HW4 Tesla shows"""
  lines = report(DAS_status2={"DAS_longCollisionWarning": 15}, DAS_status={"DAS_forwardCollisionWarning": 3})
  assert ["stop sign" in lines[0], "forward collision" in lines[1], len(lines)] == [True, True, 2]


def test_other_buses_do_not_count():
  assert len(report(bus=0)) == 4


def test_only_options_that_are_on_are_named():
  assert report(onnxruntime=False) == []
  assert len(report(onnxruntime=False, enabled=("HelioraVisionLights", "HelioraUAESignDetector"))) == 2
  assert len(report(enabled=("HelioraTeslaNav",))) == 1
  assert report(enabled=("HelioraTeslaNav",), nav=True) == []


@pytest.mark.parametrize("onnxruntime, compiled, works", [(True, False, True), (False, True, True), (False, False, False)])
def test_object_detector(onnxruntime, compiled, works):
  assert (report(enabled=("HelioraObjectDetector",), onnxruntime=onnxruntime, detector_compiled=compiled) == []) == works
