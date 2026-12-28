"""Replays a synthetic log through the FSD overlay. No recorded drives are used here."""
import copy
import math

import pytest

from openpilot.selfdrive.heliora.fsd_parity import TESLA_ACCEL_MIN, TL_NONE, TL_RED, FSDOutputs
from openpilot.selfdrive.heliora.fsd_runtime import FSDRuntime, apply_longitudinal
from openpilot.selfdrive.heliora.uae_osm import UAEMapIndex
from openpilot.selfdrive.heliora.uae_signd import detector_enabled, map_limit_kph
from openpilot.tools.lib.logreader import LogReader
from tools.heliora_sim.replay_fsd import MemoryParams, ReplaySM, compare, refuse_private, replay, synthetic_drive, violations


@pytest.fixture(scope="module")
def events():
  data = b"".join(e.as_builder().to_bytes() for e in synthetic_drive())
  return list(LogReader.from_bytes(data))


@pytest.fixture(scope="module")
def rows(events):
  return replay(events)


def at(rows, t):
  return min(rows, key=lambda r: abs(r["t"] - t))


def test_no_rule_is_broken(rows):
  assert len(rows) == 2000
  assert violations(rows) == []


def test_overtake_waits_for_the_driver(rows):
  assert at(rows, 5.0)["proposal"] == "none"
  assert at(rows, 20.0)["proposal"] == "left"
  assert "indicator" in at(rows, 20.0)["advisory"]
  started = [r["t"] for r in rows if r["started"]]
  assert len(started) == 1 and 30.0 <= started[0] <= 30.2, "only once the indicator is on, and never beside the car at 55 s"


def test_car_in_the_blind_spot_withdraws_the_offer(rows):
  assert at(rows, 42.0)["proposal"] == "none"


def test_quiet_overlay_leaves_the_stock_plan_alone(rows):
  assert all(r["accel"] == r["a_stock"] and not r["stop"] for r in rows)


def test_replay_is_repeatable(events, rows):
  assert compare(rows, replay(events)) == []


def test_red_light_only_ever_brakes(events):
  rows = replay(events[:400], {"HelioraDASTrafficLight": TL_RED, "HelioraDASStopLineM": 60.0})
  assert violations(rows) == []
  assert min(r["accel"] for r in rows) < -1.0
  assert min(r["accel"] for r in rows) >= TESLA_ACCEL_MIN


def test_master_switch_off_changes_nothing(events):
  rows = replay(events, {"HelioraFSD": False, "HelioraDASTrafficLight": TL_RED, "HelioraDASStopLineM": 60.0})
  assert all(r["accel"] == r["a_stock"] and r["proposal"] == "none" and r["desire"] in ("0", "none") and not r["advisory"] for r in rows)


@pytest.mark.parametrize("change, message", [
  ({"accel": math.nan}, "not a number"),
  ({"accel": -4.0}, "outside the Tesla limits"),
  ({"accel": 1.0}, "harder than the stock plan"),
  ({"started": True, "blinker": "none", "desire": "laneChangeLeft"}, "without the indicator"),
  ({"started": True, "blinker": "left", "blindspot": [True, False], "desire": "laneChangeLeft"}, "occupied side"),
  ({"started": True, "blinker": "left", "desire": "none"}, "without a direction"),
])
def test_the_checker_catches_each_violation(rows, change, message):
  found = violations([copy.deepcopy(rows[0]) | change])
  assert any(message in f for f in found)


def test_compare_reports_what_changed(rows):
  other = copy.deepcopy(rows[:3])
  other[1]["accel"] -= 1.0
  other[2]["proposal"] = "right"
  changes = compare(rows[:3], other)
  assert len(changes) == 2 and "accel" in changes[0] and "proposal" in changes[1]
  assert compare(rows[:3], other[:2]) == ["3 frames before, 2 now"]


@pytest.mark.parametrize("name", ["sim-holdout/rlog.zst", "/data/hold_out/x", "user-drives/a", "UserDrives/a", "user_drive.zst"])
def test_private_data_is_refused(name):
  with pytest.raises(ValueError, match="must not be replayed"):
    refuse_private(name)


def test_runtime_survives_empty_messages():
  out = FSDRuntime(MemoryParams()).update(ReplaySM())
  assert out.proposed_lane_change == "none"


@pytest.mark.parametrize("a_target, reasons, stop, expected", [
  (-2.0, ["vru_stop"], True, (-2.0, True)),
  (-0.2, ["vru_stop"], False, (-0.5, False)),
  (1.5, ["speed_profile"], False, (-0.5, False)),
  (-3.0, ["follow_gap"], True, (-0.5, False)),
  (-3.0, [], True, (-0.5, False)),
  (math.inf, ["vru_stop"], False, (-0.5, False)),
  (math.nan, ["vru_stop"], False, (-0.5, False)),
])
def test_overlay_can_only_be_more_careful(a_target, reasons, stop, expected):
  assert apply_longitudinal(-0.5, False, FSDOutputs(a_target=a_target, reasons=reasons, should_stop=stop)) == expected


def test_stock_stop_is_never_cancelled():
  assert apply_longitudinal(-0.5, True, FSDOutputs(a_target=-1.0, reasons=["vru_stop"], should_stop=False)) == (-1.0, True)


def test_sign_daemon_needs_every_switch():
  assert detector_enabled(True, True, True)
  assert not any(detector_enabled(*f) for f in ((False, True, True), (True, False, True), (True, True, False)))


def test_map_limit_is_zero_away_from_mapped_places():
  assert map_limit_kph(UAEMapIndex.load(), 0.0, 0.0) == 0.0


@pytest.mark.parametrize("ahead, light", [(True, TL_RED), (False, TL_NONE)])
def test_traffic_light_ahead_without_a_color_counts_as_red(ahead, light):
  """This raised NameError, so the whole overlay was skipped on the approach to such a light."""
  params = MemoryParams({"HelioraDASTrafficLight": TL_NONE, "HelioraDASTrafficLightAhead": ahead})
  assert FSDRuntime(params).build_inputs(ReplaySM()).traffic_light == light
