"""Gaps in the lane beside us: when to wait, and how gently the speed follows."""
import math
from dataclasses import replace
from itertools import pairwise

import pytest

from openpilot.selfdrive.heliora.gap_choice import (
  ACCEL_LIMIT, JERK, LANE_END_DECEL_MAX, LET_PASS_DECEL, MATCH_DECEL, FrontCar, FrontTracker, GapChooser, GapInputs, LaneEnd, idm_accel, lane_end_m,
)

DT = 0.05


def ask(**kw):
  return replace(GapInputs(dt=DT, v_ego=25.0, a_ego=0.0, v_want=30.0, indicator="left", known=True, front_measured=True), **kw)


def run(chooser, seconds, **kw):
  return [chooser.update(ask(**kw)) for _ in range(round(seconds / DT))]


@pytest.mark.parametrize("hold, kw", [
  (False, {}),
  (True, {"known": False}),
  (True, {"occupied": True}),
  (True, {"front": FrontCar(5.0, 24.0)}),
  (False, {"front": FrontCar(60.0, 25.0)}),
  (True, {"speed_limit": 33.0}),  # 30 km/h slower than the traffic that may come from behind
  (False, {"speed_limit": 33.0, "indicator": "right"}),
  (False, {"speed_limit": 33.0, "must_move": True}),
  (False, {"known": False, "indicator": "none"}),
])
def test_when_the_indicator_has_to_wait(hold, kw):
  assert GapChooser().update(ask(**kw)).hold is hold


def test_without_the_detector_a_car_that_passed_gets_time_to_move_on():
  chooser = GapChooser()
  run(chooser, 1.0, occupied=True, front_measured=False)
  assert chooser.update(ask(front_measured=False)).hold
  assert not run(chooser, 3.0, front_measured=False)[-1].hold


def test_a_car_that_stays_beside_us_is_let_past_but_not_for_ever():
  plans = run(GapChooser(), 30.0, occupied=True)
  assert min(p.a_max for p in plans) == pytest.approx(-LET_PASS_DECEL)
  assert plans[-1].a_max == math.inf
  assert all(p.a_max == math.inf for p in run(GapChooser(), 10.0, occupied=True, front_measured=False)), "never fall back blind"


@pytest.mark.parametrize("a_ego", [-1.0, 0.0, 1.0, 2.0])
def test_the_speed_limit_never_steps(a_ego):
  chooser = GapChooser()
  close = FrontCar(8.0, 22.0)
  a = [p.a_max for p in [*run(chooser, 4.0, a_ego=a_ego, front=close), *run(chooser, 1.0, a_ego=a_ego), *run(chooser, 5.0, a_ego=a_ego, indicator="none")]]
  assert abs(a[0] - a_ego) <= JERK * DT + 1e-6
  assert min(a) >= -MATCH_DECEL
  limited = [x for x in a if math.isfinite(x)]
  assert max(abs(y - x) for x, y in pairwise(limited)) <= JERK * DT + 1e-6
  assert a[-1] == math.inf and limited[-1] >= ACCEL_LIMIT - JERK * DT


def test_a_much_slower_car_is_passed_not_followed():
  slow = FrontCar(30.0, 17.0)
  plans = run(GapChooser(), 3.0, front=slow)
  assert all(p.hold and p.a_max == math.inf for p in plans)
  assert run(GapChooser(), 3.0, front=slow, must_move=True)[-1].a_max < 0.0


def test_lane_end_without_a_gap_slows_down():
  plan = run(GapChooser(), 5.0, occupied=True, lane_end_m=100.0)[-1]
  assert -LANE_END_DECEL_MAX <= plan.a_max < -LET_PASS_DECEL and "Lane ends" in plan.advisory
  assert run(GapChooser(), 5.0, lane_end_m=100.0)[-1].a_max == math.inf, "with a gap there is no reason to brake"


def test_no_speeding_up_towards_an_unmeasured_car_while_changing():
  assert run(GapChooser(), 3.0, changing=True, front_measured=False)[-1].a_max <= 0.0
  assert run(GapChooser(), 3.0, changing=True)[-1].a_max == math.inf


def test_idm():
  assert idm_accel(0.0, 30.0) == pytest.approx(1.5)
  assert idm_accel(30.0, 30.0) == pytest.approx(0.0)
  assert idm_accel(25.0, 30.0, 15.0, 20.0) < -2.0


def test_front_tracker_smooths_and_forgets():
  tracker = FrontTracker()
  assert tracker.update(FrontCar(40.0, 20.0), 20.0, DT) is None
  cars = [tracker.update(FrontCar(40.0 + 4.0 * (-1) ** i, 20.0), 20.0, DT) for i in range(60)]
  assert cars[-1] is not None and abs(cars[-1].gap - 40.0) < 1.0 and abs(cars[-1].v - 20.0) < 1.0
  assert tracker.update(None, 20.0, DT) is not None
  assert [tracker.update(None, 20.0, DT) for _ in range(25)][-1] is None


X = [5.0 * i for i in range(40)]


def taper(start):
  return [1.8 - 0.05 * min(max(0.0, x - start), 72.0) for x in X]


def test_lane_end_needs_two_sure_lines_that_meet():
  left, sure = [-1.8] * 40, [0.9] * 4
  assert lane_end_m(X, left, taper(60.0), sure) == pytest.approx(90.0)
  assert lane_end_m(X, left, [1.8] * 40, sure) == math.inf
  assert lane_end_m(X, left, taper(60.0), [0.9, 0.9, 0.3, 0.9]) == math.inf
  assert lane_end_m([], [], [], sure) == lane_end_m(X, left, taper(60.0), []) == math.inf


def test_lane_end_must_stay_in_one_place():
  steady, jumping, v = LaneEnd(), LaneEnd(), 20.0
  for i in range(40):
    a = steady.update(150.0 - v * DT * i, v, DT)
    b = jumping.update(150.0 if i % 2 else 40.0, v, DT)
  assert a == pytest.approx(150.0 - v * DT * 39)
  assert b == math.inf
  assert [steady.update(math.inf, v, DT) for _ in range(25)][-1] == math.inf


def test_lane_end_is_remembered_inside_the_taper():
  end, v = LaneEnd(), 10.0
  for i in range(40):
    end.update(60.0 - v * DT * i, v, DT)
  assert [end.update(math.inf, v, DT) for _ in range(40)][-1] == pytest.approx(60.0 - v * DT * 79, abs=0.1)
