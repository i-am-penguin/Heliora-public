"""Early alerts when the car is unsure, and handing the car back to the driver."""
import math
from itertools import pairwise

import pytest

from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.heliora.driving_confidence import DrivingConfidence, RoadView, road_unclear
from openpilot.selfdrive.selfdrived.events import ET, EVENTS, Priority
from openpilot.selfdrive.selfdrived.state import SOFT_DISABLE_TIME
from tools.heliora_sim.handover_eval import CURVE, KPH, SCENARIOS, UNCLEAR, Handover, Look, Scenario, evaluate

EventName = log.OnroadEvent.EventName
State = log.SelfdriveState.OpenpilotState
EARLY = (EventName.roadUnclear, EventName.roadUnclearTakeOver, EventName.cameraUnstable)


def frame(**look):
  return Handover.model(Look(**look), 100 * KPH).modelV2


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_scenario(scenario):
  result = evaluate(scenario)
  assert result["ok"], result
  if scenario.fault:
    # an early alert must not make the handover of a fault longer or shorter
    assert result["steering_ends"] - result["handover_start"] == pytest.approx(SOFT_DISABLE_TIME, abs=2 * DT_CTRL)


def test_early_alerts_only_warn():
  assert SOFT_DISABLE_TIME == 3
  for event in EARLY:
    assert set(EVENTS[event]) == {ET.WARNING}
    assert EVENTS[event][ET.WARNING].priority == Priority.LOW


@pytest.mark.parametrize("look", [UNCLEAR, {"drop_perc": 0.9}], ids=["road", "camera"])
@pytest.mark.parametrize("takeover", ["brakePressed", "steeringDisengage"])
def test_driver_takes_over_at_once(look, takeover):
  h = Handover().run(Scenario("", lambda t: Look(curvature=CURVE, **look), duration=5))
  assert set(h.sd.events.names) & set(EARLY)
  h.step(Look(curvature=CURVE, driver={takeover: True}, **look), 100 * KPH)
  assert h.sd.state_machine.state == State.disabled
  h.step(Look(curvature=CURVE, **look), 100 * KPH)
  assert not set(h.sd.events.names) & set(EARLY)


@pytest.mark.parametrize("level,text", [("two", "Pay Attention"), ("three", "DISENGAGE IMMEDIATELY")])
def test_driver_monitoring_alerts_come_first(level, text):
  watching = Scenario("", lambda t: Look(driver_monitoring={"alertLevel": level if t > 5 else "none", "activePolicy": "vision"}, **UNCLEAR), duration=8)
  h = Handover().run(watching)
  assert h.alerts[round(4.9 / DT_CTRL)].alert_text_1 == "Take Control"
  assert all(a.alert_text_1 == text for a in h.alerts[round(5.1 / DT_CTRL):])


def test_stronger_alert_comes_sooner_in_a_curve():
  def take_over_at(curvature):
    monitor = DrivingConfidence(DT_CTRL)
    model = frame(curvature=curvature, **UNCLEAR)
    for i in range(1000):
      monitor.update(model, True, 0.0, 100 * KPH, True)
      if monitor.road == RoadView.take_over:
        return i * DT_CTRL
  assert take_over_at(CURVE) == pytest.approx(1.5, abs=0.02)
  assert take_over_at(-CURVE) == pytest.approx(1.5, abs=0.02)
  assert take_over_at(0.0) == pytest.approx(3.0, abs=0.02)


def test_alert_does_not_flicker():
  """Every other model frame is clear. The alert comes once and stays."""
  monitor = DrivingConfidence(DT_CTRL)
  seen = []
  for i in range(1000):
    monitor.update(frame(**UNCLEAR) if (i // 5) % 2 == 0 else frame(), i % 5 == 0, 0.0, 100 * KPH, True)
    seen.append(monitor.road != RoadView.clear)
  assert sum(b and not a for a, b in pairwise(seen)) <= 1


@pytest.mark.parametrize("name", ["path_std", "edge_std", "line_prob"])
def test_nan_is_not_a_clear_road(name):
  assert road_unclear(frame(**(UNCLEAR | {name: math.nan})))


def test_empty_model_message():
  assert not road_unclear(log.ModelDataV2())
