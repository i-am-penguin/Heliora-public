"""Lane-change state machine: the indicator, the occupied side, and the 20 mph floor always win."""
from types import SimpleNamespace

import pytest

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN, LANE_CHANGE_START_TIME, LANE_CHANGE_TIME_MAX, DesireHelper

Desire, Direction, State = log.Desire, log.LaneChangeDirection, log.LaneChangeState


def car(blinker="none", v=25.0, blocked="none", torque=0.0):
  return SimpleNamespace(vEgo=v, leftBlinker=blinker in ("left", "both"), rightBlinker=blinker in ("right", "both"), steeringPressed=torque != 0.0,
                         steeringTorque=torque, leftBlindspot=blocked == "left", rightBlindspot=blocked == "right")


def run(helper, cs, frames=1, prob=0.5, **kwargs):
  for _ in range(frames):
    helper.update(cs, True, prob, **kwargs)
  return helper


@pytest.mark.parametrize("side, desire", [("left", Desire.laneChangeLeft), ("right", Desire.laneChangeRight)])
def test_a_signalled_proposal_starts_the_change(side, desire):
  helper = run(DesireHelper(), car(), 5, auto_lane_change_dir=side)
  assert helper.desire == Desire.none, "a proposal alone never steers"
  run(helper, car(side), 2, auto_lane_change_dir=side)
  assert (helper.lane_change_state, helper.desire) == (State.laneChangeStarting, desire)


@pytest.mark.parametrize("side, wrong", [("left", "right"), ("right", "left")])
def test_a_proposal_needs_its_own_indicator(side, wrong):
  for cs in (car("both"), car(wrong), car("none", torque=2.0)):
    helper = DesireHelper()
    for _ in range(40):
      assert run(helper, cs, auto_lane_change_dir=side).desire == Desire.none


def test_below_the_minimum_speed_nothing_arms():
  helper = run(DesireHelper(), car("left", v=LANE_CHANGE_SPEED_MIN - 0.1))
  assert helper.lane_change_state == State.off


def test_unproposed_change_needs_a_nudge_the_same_way():
  helper = run(DesireHelper(), car("left"), 10)
  assert helper.lane_change_state == State.preLaneChange
  run(helper, car("left", torque=-2.0), 5)
  assert helper.lane_change_state == State.preLaneChange
  run(helper, car("left"))
  run(helper, car("left", torque=2.0))
  assert helper.desire == Desire.laneChangeLeft


@pytest.mark.parametrize("camera", [False, True])
@pytest.mark.parametrize("side", ["left", "right"])
def test_occupied_side_holds_and_then_aborts(side, camera):
  blocked = {f"{side}_multicam_blocked": True} if camera else {}
  busy = car(side, blocked="none" if camera else side)
  helper = run(DesireHelper(), busy, 40, auto_lane_change_dir=side, **blocked)
  assert helper.desire == Desire.none
  run(helper, car(side), auto_lane_change_dir=side)
  assert helper.lane_change_state == State.laneChangeStarting
  run(helper, busy, auto_lane_change_dir=side, **blocked)
  assert (helper.lane_change_state, helper.desire) == (State.preLaneChange, Desire.none)


@pytest.mark.parametrize("nudge", [False, True])
def test_slowing_below_the_minimum_cancels_a_waiting_change(nudge):
  """The cancel used to be undone in the same frame, leaving a running lane change with no direction."""
  helper = run(DesireHelper(), car("left"), 2)
  assert helper.lane_change_state == State.preLaneChange
  slow = car("left", v=LANE_CHANGE_SPEED_MIN - 1.0, torque=2.0 if nudge else 0.0)
  run(helper, slow, auto_lane_change_dir="none" if nudge else "left")
  assert (helper.lane_change_state, helper.lane_change_direction, helper.desire) == (State.off, Direction.none, Desire.none)


def test_the_change_ends_and_does_not_repeat_by_itself():
  helper = run(DesireHelper(), car("left"), 2, auto_lane_change_dir="left")
  run(helper, car("left"), int(1.0 / DT_MDL), prob=0.0)
  assert (helper.lane_change_state, helper.desire) == (State.preLaneChange, Desire.none)
  run(helper, car())
  assert helper.lane_change_state == State.off


def test_disengaging_stops_everything():
  helper = run(DesireHelper(), car("left"), 2, auto_lane_change_dir="left")
  helper.update(car("left"), False, 0.5, auto_lane_change_dir="left")
  assert (helper.lane_change_state, helper.desire) == (State.off, Desire.none)


def started(side="left"):
  helper = run(DesireHelper(), car(side), 2, auto_lane_change_dir=side)
  assert helper.lane_change_state == State.laneChangeStarting
  return helper


OTHER = {"left": "right", "right": "left"}
DIRECTION = {"left": Direction.left, "right": Direction.right}


@pytest.mark.parametrize("side, torque", [("left", 2.0), ("right", -2.0)])
def test_a_nudge_works_on_both_sides(side, torque):
  helper = run(DesireHelper(), car(side), 2)
  run(helper, car(side, torque=-torque))
  assert helper.lane_change_state == State.preLaneChange, "pushed the other way"
  run(helper, car(side))
  run(helper, car(side, torque=torque))
  assert (helper.lane_change_state, helper.lane_change_direction) == (State.laneChangeStarting, DIRECTION[side])


def test_a_hand_already_on_the_wheel_when_engaging_is_not_a_nudge():
  helper = DesireHelper()
  helper.update(car("none", torque=2.0), False, 0.5)
  run(helper, car("left", torque=2.0), 40)
  assert helper.lane_change_state == State.preLaneChange
  run(helper, car("left"))
  run(helper, car("left", torque=2.0))
  assert helper.lane_change_state == State.laneChangeStarting


def test_a_nudge_held_from_before_the_indicator_counts():
  helper = run(DesireHelper(), car(), 2)
  run(helper, car(torque=2.0), 5)
  run(helper, car("left", torque=2.0), 2)
  assert helper.lane_change_state == State.laneChangeStarting


@pytest.mark.parametrize("cs", [car("left", blocked="right"), car("right", blocked="left")], ids=["left", "right"])
@pytest.mark.parametrize("camera", [False, True])
def test_traffic_on_the_other_side_does_not_matter(cs, camera):
  side = "left" if cs.leftBlinker else "right"
  blocked = {f"{OTHER[side]}_multicam_blocked": camera}
  helper = run(DesireHelper(), cs, 2, auto_lane_change_dir=side, **blocked)
  run(helper, cs, 10, auto_lane_change_dir=side, **blocked)
  assert (helper.lane_change_state, helper.lane_change_direction) == (State.laneChangeStarting, DIRECTION[side])


@pytest.mark.parametrize("v, state", [(LANE_CHANGE_SPEED_MIN - 0.01, State.off), (LANE_CHANGE_SPEED_MIN, State.preLaneChange)])
def test_minimum_speed(v, state):
  assert LANE_CHANGE_SPEED_MIN == pytest.approx(8.94, abs=0.01)  # 20 mph, the same floor nav planning uses
  assert run(DesireHelper(), car("left", v=v), 5).lane_change_state == state


def test_indicator_from_below_the_minimum_speed_needs_a_new_tap():
  helper = run(DesireHelper(), car("left", v=5.0), 5)
  run(helper, car("left"), 5, auto_lane_change_dir="left")
  assert helper.lane_change_state == State.off
  run(helper, car())
  run(helper, car("left"), 2, auto_lane_change_dir="left")
  assert helper.lane_change_state == State.laneChangeStarting


def test_switching_the_indicator_switches_the_side():
  helper = run(DesireHelper(), car("left"), 2)
  assert helper.lane_change_direction == Direction.left
  run(helper, car("right"))
  assert (helper.lane_change_state, helper.lane_change_direction) == (State.preLaneChange, Direction.right)
  run(helper, car("right"), auto_lane_change_dir="left")
  assert helper.lane_change_state == State.preLaneChange, "a left proposal is not a yes to the right"


@pytest.mark.parametrize("cs", [car(), car("both")], ids=["canceled", "hazards"])
def test_cancelling_the_indicator_cancels_a_waiting_change(cs):
  helper = run(DesireHelper(), car("left"), 2)
  run(helper, cs, auto_lane_change_dir="left")
  assert (helper.lane_change_state, helper.lane_change_direction) == (State.off, Direction.none)


def test_a_running_change_ignores_the_stalk():
  """Tesla cancels a tapped indicator after three blinks, in the middle of the change."""
  for cs in (car(), car("right")):
    helper = started()
    run(helper, cs, 20)
    assert (helper.lane_change_state, helper.desire) == (State.laneChangeStarting, Desire.laneChangeLeft)


@pytest.mark.parametrize("prob, done", [(0.019, True), (0.021, False)])
def test_the_change_ends_when_the_model_says_so(prob, done):
  helper = started()
  run(helper, car(), int(LANE_CHANGE_START_TIME / DT_MDL) - 1, prob=0.0)
  assert helper.lane_change_state == State.laneChangeStarting, "the model needs half a second to notice the request"
  run(helper, car(), 2, prob=prob)
  assert (helper.lane_change_state == State.off) == done
  if done:
    assert (helper.lane_change_direction, helper.desire) == (Direction.none, Desire.none)


def test_a_change_that_never_ends_is_given_up():
  helper = started()
  run(helper, car("left"), int((LANE_CHANGE_TIME_MAX - 0.5) / DT_MDL), auto_lane_change_dir="left")
  assert helper.lane_change_state == State.laneChangeStarting
  run(helper, car("left"), 25, auto_lane_change_dir="left")
  assert (helper.lane_change_state, helper.lane_change_direction) == (State.off, Direction.none), "and the old tap does not start another one"
  run(helper, car())
  run(helper, car("left"), 100, auto_lane_change_dir="left")
  assert helper.lane_change_state == State.laneChangeStarting, "a new tap gets the full time again"


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_second_change_gets_the_full_time(side):
  helper = started(side)
  run(helper, car(side), int(8.0 / DT_MDL))
  run(helper, car(side), 2, prob=0.0)
  assert helper.lane_change_state == State.preLaneChange
  run(helper, car(side), int(8.0 / DT_MDL), auto_lane_change_dir=side)
  assert helper.lane_change_state == State.laneChangeStarting


@pytest.mark.parametrize("side", ["left", "right"])
def test_abort_without_the_indicator_ends_the_change(side):
  helper = run(started(side), car(), 5)
  run(helper, car(blocked=side))
  assert (helper.lane_change_state, helper.lane_change_direction, helper.desire) == (State.off, Direction.none, Desire.none)


def test_reengaging_with_the_indicator_still_on():
  """It may arm the change, but it must not start one: that still takes a nudge or a proposal."""
  helper = started()
  helper.update(car("left"), False, 0.5)
  assert helper.lane_change_direction == Direction.none
  run(helper, car("left"))
  assert (helper.lane_change_state, helper.desire) == (State.preLaneChange, Desire.none)


@pytest.mark.parametrize("name", ["turnLeft", "turnRight", "keepLeft", "keepRight", "none", "laneChangeLeft", "nonsense", ""])
def test_route_desires(name):
  """Only the four route desires pass. A lane change can never be requested this way, because it would skip the indicator."""
  expected = getattr(Desire, name) if name in ("turnLeft", "turnRight", "keepLeft", "keepRight") else Desire.none
  assert run(DesireHelper(), car(), 3, nav_desire=name).desire == expected
  assert run(started("right"), car("right"), nav_desire=name).desire == Desire.laneChangeRight, "a running change comes first"


@pytest.mark.parametrize("camera", [False, True])
@pytest.mark.parametrize("side", ["left", "right"])
def test_traffic_on_the_other_side_never_interrupts(side, camera):
  blocked = {f"{OTHER[side]}_multicam_blocked": True} if camera else {}
  cs = car(side, blocked="none" if camera else OTHER[side])
  helper = run(DesireHelper(), cs, 2, auto_lane_change_dir=side, **blocked)
  for _ in range(20):
    assert helper.lane_change_state == State.laneChangeStarting, "an abort would restart at once, so look at every frame"
    run(helper, cs, auto_lane_change_dir=side, **blocked)


def test_torque_without_a_steering_press_is_not_a_nudge():
  cs = car("left", torque=2.0)
  cs.steeringPressed = False
  assert run(DesireHelper(), cs, 20).lane_change_state == State.preLaneChange


def test_indicator_already_on_at_engagement_arms_the_change():
  helper = DesireHelper()
  helper.update(car("left"), False, 0.0)
  assert run(helper, car("left")).lane_change_state == State.preLaneChange


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_change_finished_without_the_indicator_switches_off(side):
  helper = run(started(side), car(), int(1.0 / DT_MDL))
  assert helper.lane_change_state == State.laneChangeStarting
  run(helper, car(), prob=0.0)
  assert (helper.lane_change_state, helper.lane_change_direction, helper.desire) == (State.off, Direction.none, Desire.none)
