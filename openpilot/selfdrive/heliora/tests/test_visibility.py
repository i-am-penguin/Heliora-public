"""Fog, glare and a dirty lens slow the car gently. Night, traffic and a short loss of the picture do not."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.heliora.fsd_parity import GENTLE_BRAKE
from openpilot.selfdrive.heliora.fsd_runtime import FSDRuntime
from openpilot.selfdrive.heliora.visibility import (ALERT_S, GOOD_S, LOOK_HZ, MIN_LEAD_M, POOR, POOR_S, VERY_POOR, VERY_POOR_S,
                                                    View, ViewAlert, VisibilityTracker, horizon_contrast)
from openpilot.selfdrive.heliora.visibilityd import brightness, look, make_message
from openpilot.selfdrive.test.driving_chain import KPH, Drive, FakeSM
from tools.heliora_sim.visibility_eval import add_fog, add_glare

FOCAL = 1141.5
MIDDLE = (672.0, 380.0)
V = 30.0


def road(ground=90.0, sky=170.0, things=12, seed=0):
  """A comma four frame: sky, ground, lane lines, and some dark and bright things around the horizon"""
  rng = np.random.default_rng(seed)
  y = np.full((760, 1344), sky)
  y[380:] = ground
  for side in (-1, 1):
    for row in range(385, 760):
      x = int(672 + side * 1.4 * (row - 380))
      y[row, max(0, x - 4):max(0, x + 4)] = min(255.0, 2.2 * ground)
  for _ in range(things):
    x, w, h = rng.integers(0, 1250), rng.integers(20, 120), rng.integers(20, 90)
    y[390 - h:390, x:x + w] = rng.choice([0.3, 0.5, 1.6]) * ground
  return np.clip(y + rng.normal(0, 2, y.shape), 0, 255)


def contrast(y):
  c = horizon_contrast(y, MIDDLE, FOCAL)
  assert c is not None
  return c


@pytest.mark.parametrize("name, y", [("day", road()), ("night", road(ground=12.0, sky=2.0)), ("dawn", road(ground=30.0, sky=90.0)),
                                     ("sand", road(ground=150.0, sky=200.0))])
def test_a_clear_view_is_good(name, y):
  assert contrast(y) > 1.3 * POOR, name


def test_worse_fog_reads_lower():
  y = road()
  reads = [contrast(add_fog(y, MIDDLE[1], FOCAL, m)) for m in (2000, 500, 200, 100, 50)]
  assert reads == sorted(reads, reverse=True)
  assert reads[2] < POOR and reads[4] < VERY_POOR


def test_glare_and_a_covered_lens_read_poor():
  assert contrast(add_glare(road(), MIDDLE[1], 800)) < POOR
  assert contrast(np.full((760, 1344), 60.0)) < VERY_POOR
  assert contrast(np.zeros((760, 1344))) < VERY_POOR


def test_no_horizon_no_opinion():
  assert horizon_contrast(road(), (672.0, 20.0), FOCAL) is None
  assert horizon_contrast(road(), (672.0, 750.0), FOCAL) is None


def track(tracker, value, seconds, start=0.0, v=V, lead=math.inf):
  return [tracker.update(value, v, lead, start + i / LOOK_HZ) for i in range(int(seconds * LOOK_HZ))]


def test_only_what_lasts_counts():
  assert set(track(VisibilityTracker(), 0.06, POOR_S - 2)) == {View.good}
  assert track(VisibilityTracker(), 0.06, POOR_S + 1)[-1] == View.poor
  assert set(track(VisibilityTracker(), 0.01, VERY_POOR_S - 1.5)) == {View.good}
  assert track(VisibilityTracker(), 0.01, VERY_POOR_S + 1)[-1] == View.very_poor


def test_flicker_does_not_count():
  tracker = VisibilityTracker()
  assert {tracker.update(0.02 if i % 2 else 0.3, V, math.inf, i / LOOK_HZ) for i in range(200)} == {View.good}


def test_gets_better_step_by_step():
  tracker = VisibilityTracker()
  track(tracker, 0.01, 10)
  views = track(tracker, 0.3, 3 * GOOD_S, start=10)
  assert views[0] == View.very_poor and views[-1] == View.good
  assert views == sorted(views, reverse=True)


@pytest.mark.parametrize("v, lead", [(8.0, math.inf), (V, MIN_LEAD_M - 5)])
def test_walls_and_trucks_do_not_count(v, lead):
  assert set(track(VisibilityTracker(), 0.01, 60, v=v, lead=lead)) == {View.good}


def sm_with(rpy=(0.0, 0.0, 0.0), status=log.ExtrinsicsCalibration.Status.calibrated):
  sm = FakeSM()
  sm.set("extrinsicsCalibration", log.ExtrinsicsCalibration(calStatus=status, rpyCalib=list(rpy)))
  sm.set("deviceState", log.DeviceState(deviceType="mici"))
  sm.set("narrowRoadCameraState", log.FrameData(sensor="os04c10"))
  sm.set("carState", SimpleNamespace(vEgo=V))
  return sm


def test_daemon_reads_a_frame():
  y = np.zeros((760, 1408), np.uint8)
  y[:, :1344] = add_fog(road(), MIDDLE[1], FOCAL, 60)
  buf = SimpleNamespace(data=y.tobytes() + bytes(1000), stride=1408, height=760, width=1344)
  assert np.array_equal(brightness(buf), y[:, :1344])
  tracker = VisibilityTracker()
  for i in range(20):
    out = look(sm_with(), brightness(buf), tracker, i / LOOK_HZ).helioraVisibility
  assert out.available and out.view == "veryPoor" and out.contrast < VERY_POOR


def test_daemon_follows_the_calibration():
  """A comma that looks up by 5 degrees sees the horizon lower in the picture"""
  shift = round(FOCAL * math.tan(math.radians(5)))
  y = np.roll(road(), shift, axis=0)
  y[:shift] = 170.0
  good = look(sm_with((0.0, -math.radians(5), 0.0)), y, VisibilityTracker(), 0.0).helioraVisibility.contrast
  wrong = look(sm_with((0.0, math.radians(5), 0.0)), y, VisibilityTracker(), 0.0).helioraVisibility.contrast
  assert good == pytest.approx(contrast(road()), rel=0.15) and wrong < 0.5 * good


def test_daemon_has_no_opinion_without_calibration():
  out = look(sm_with(status=log.ExtrinsicsCalibration.Status.uncalibrated), road(), VisibilityTracker(), 0.0).helioraVisibility
  assert not out.available and out.view == "good" and out.fallbackReason == "not calibrated"


def drive(v_kph, view, seconds, lag_s=0.0):
  d = Drive(v_kph)
  build = d.planner.fsd.build_inputs

  def build_inputs(sm):
    sm.set("helioraVisibility", make_message(view(d.t)).helioraVisibility, sm.logMonoTime["carState"] - int(lag_s * 1e9))
    return build(sm)

  d.planner.fsd.build_inputs = build_inputs
  return d.run(seconds)


@pytest.mark.parametrize("view, cap", [(View.poor, 80), (View.very_poor, 60)])
def test_slows_down_gently_and_picks_up_again(view, cap):
  d = drive(120, lambda t: view if 2 < t < 35 else View.good, 75.0)
  assert min(d.speeds) / KPH == pytest.approx(cap, abs=2.5)
  assert d.hardest >= -GENTLE_BRAKE - 0.01
  assert max(abs(np.diff(d.accels[5:]))) / DT_MDL < 2.5
  assert d.speeds[-1] / KPH > 112


def test_eases_off_first_when_speeding_up():
  d = Drive(70, 120)
  d.planner.fsd._view = lambda sm: View.poor if d.t >= 4.0 else View.good
  d.run(16.0)
  assert max(d.accels) > 1.5 and d.hardest >= -GENTLE_BRAKE - 0.01
  assert min(np.diff(d.accels)) / DT_MDL > -2.5


def test_changes_nothing_when_slow_enough_or_good():
  clear = drive(70, lambda t: View.good, 15.0)
  assert clear.accels == drive(70, lambda t: View.poor, 15.0).accels
  assert clear.accels == drive(70, lambda t: View.very_poor, 15.0, lag_s=5.0).accels  # an old report


def test_view_reads_every_level():
  sm = FakeSM()
  for view in View:
    sm.set("helioraVisibility", make_message(view).helioraVisibility)
    assert FSDRuntime._view(sm) == view


def test_alert_comes_once_for_each_step_down():
  alert = ViewAlert(0.01)

  def seconds(view, active=True, steps=2000):
    return sum(alert.update(view, active) for _ in range(steps)) * 0.01
  assert seconds(View.good) == 0
  assert seconds(View.poor) == pytest.approx(ALERT_S, abs=0.05)
  assert seconds(View.very_poor) == pytest.approx(ALERT_S, abs=0.05)
  assert seconds(View.poor) == 0
  assert seconds(View.poor, active=False) == 0
  assert seconds(View.poor) == pytest.approx(ALERT_S, abs=0.05)  # when they engage in fog
