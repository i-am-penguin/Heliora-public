"""Lane-change state machine: the indicator, the occupied side, and the 20 mph floor always win."""
from types import SimpleNamespace

import pytest

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN, LANE_CHANGE_START_TIME, LANE_CHANGE_TIME_MAX, DesireHelper
from openpilot.selfdrive.heliora.sunnypilot.relc import RoadEdgeLaneChangeController

Desire, Direction, State = log.Desire, log.LaneChangeDirection, log.LaneChangeState


def car(blinker="none", v=25.0, blocked="none", torque=0.0):
  return SimpleNamespace(vEgo=v, leftBlinker=blinker in ("left", "both"), rightBlinker=blinker in ("right", "both"), steeringPressed=torque != 0.0,
                         steeringTorque=torque, brakePressed=False, leftBlindspot=blocked == "left", rightBlindspot=blocked == "right")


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


SECOND = int(1.0 / DT_MDL)
SLOW = LANE_CHANGE_SPEED_MIN - 2.0
TURN = {"left": Desire.turnLeft, "right": Desire.turnRight}


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_indicator_alone_starts_a_change_after_a_second(side):
  helper = run(DesireHelper(), car(side), SECOND - 1, follow_indicator=True)
  assert helper.lane_change_state == State.preLaneChange
  run(helper, car(side), 4, follow_indicator=True)
  assert (helper.lane_change_state, helper.lane_change_direction) == (State.laneChangeStarting, DIRECTION[side])


def test_one_indicator_is_one_change():
  helper = run(DesireHelper(), car("left"), SECOND + 3, follow_indicator=True)
  run(helper, car("left"), 20, prob=0.0, follow_indicator=True)
  run(helper, car("left"), 10 * SECOND, prob=0.0, follow_indicator=True)
  assert helper.lane_change_state == State.preLaneChange
  run(helper, car(), 2, follow_indicator=True)
  run(helper, car("left"), SECOND + 3, follow_indicator=True)
  assert helper.lane_change_state == State.laneChangeStarting


@pytest.mark.parametrize("camera", [False, True])
@pytest.mark.parametrize("side", ["left", "right"])
def test_a_car_beside_holds_the_change_until_a_second_after_it_left(side, camera):
  blocked = {f"{side}_multicam_blocked": True} if camera else {}
  busy = car(side, blocked="none" if camera else side)
  helper = run(DesireHelper(), busy, 10 * SECOND, follow_indicator=True, **blocked)
  assert helper.lane_change_state == State.preLaneChange
  run(helper, car(side), SECOND - 1, follow_indicator=True)
  assert helper.lane_change_state == State.preLaneChange
  run(helper, car(side), 3, follow_indicator=True)
  assert helper.lane_change_state == State.laneChangeStarting


def test_an_aborted_change_does_not_start_again_by_itself():
  helper = run(DesireHelper(), car("left"), SECOND + 3, follow_indicator=True)
  run(helper, car("left", blocked="left"), follow_indicator=True)
  run(helper, car("left"), 5 * SECOND, follow_indicator=True)
  assert helper.lane_change_state == State.preLaneChange


def test_no_change_over_the_edge_of_the_road_without_a_nudge():
  helper = run(DesireHelper(), car("right"), 10 * SECOND, follow_indicator=True, right_edge=True, auto_lane_change_dir="right")
  assert helper.lane_change_state == State.preLaneChange
  run(helper, car("right", torque=-2.0), follow_indicator=True, right_edge=True)
  assert helper.lane_change_state == State.laneChangeStarting


def test_switching_sides_waits_again():
  helper = run(DesireHelper(), car("left"), SECOND - 2, follow_indicator=True)
  run(helper, car("right"), 5, follow_indicator=True)
  assert helper.lane_change_state == State.preLaneChange


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_indicator_turns_at_low_speed(side):
  helper = DesireHelper()
  seen = [run(helper, car(side, v=SLOW), follow_indicator=True).desire for _ in range(200)]
  assert set(seen) == {TURN[side], Desire.none} and seen.count(Desire.none) == 2, "the request is repeated, or the model would forget it"
  assert run(helper, car(v=SLOW), follow_indicator=True).desire == Desire.none
  assert run(DesireHelper(), car(side, v=SLOW), 5).desire == Desire.none, "off without the option"
  assert run(DesireHelper(), car(side, v=SLOW, blocked=side), 5, follow_indicator=True).desire == Desire.none
  assert run(DesireHelper(), car(side, v=SLOW), 5, follow_indicator=True, **{f"{side}_lane": True}).desire == Desire.none, "a lane is not a side road"
  assert run(DesireHelper(), car("both", v=SLOW), 5, follow_indicator=True).desire == Desire.none
  helper = DesireHelper()
  helper.update(car(side, v=SLOW), False, 0.0, follow_indicator=True)
  assert helper.desire == Desire.none, "never while not steering"


def test_the_indicator_beats_the_route():
  assert run(DesireHelper(), car("right", v=SLOW), 5, follow_indicator=True, nav_desire="turnLeft").desire == Desire.turnRight


def test_slowing_for_a_side_road_changes_from_waiting_to_turning():
  helper = run(DesireHelper(), car("right"), 5 * SECOND, follow_indicator=True, right_edge=True)
  run(helper, car("right", v=SLOW), 2, follow_indicator=True)
  assert (helper.lane_change_state, helper.desire) == (State.off, Desire.turnRight)


def test_road_edge():
  """The road ends on the right: a sure edge close by and no lane line beyond it."""
  edges = [SimpleNamespace(y=[-7.0]), SimpleNamespace(y=[2.5])]
  relc = RoadEdgeLaneChangeController()
  for _ in range(SECOND + 2):
    relc.update([0.3, 0.1], [0.9, 1.0, 1.0, 0.05], 25.0, edges)
  assert (relc.left_edge_detected, relc.right_edge_detected) == (False, True)
  for _ in range(SECOND):
    relc.update([0.3, 0.1], [0.9, 1.0, 1.0, 0.9], 25.0, edges)
  assert not relc.right_edge_detected


def test_an_indicator_for_the_route_starts_nothing_by_itself():
  """In a roundabout or before an exit the driver indicates for that, not for a lane change."""
  helper = run(DesireHelper(), car("right"), 5 * SECOND, follow_indicator=True, auto_lane_change_dir="hold")
  assert helper.lane_change_state == State.preLaneChange
  assert run(DesireHelper(), car("left", v=SLOW), 5, follow_indicator=True, auto_lane_change_dir="hold").desire == Desire.none


@pytest.mark.parametrize("side", ["left", "right"])
def test_unknown_side_only_lets_the_driver_start_a_change(side):
  """Tesla's blind spot warning has stopped. That is not the same as a clear lane."""
  unknown = {f"{side}_known": False}
  for kwargs in ({"follow_indicator": True}, {"auto_lane_change_dir": side}):
    helper = run(DesireHelper(), car(side), 60, **kwargs, **unknown)
    assert helper.lane_change_state == State.preLaneChange
    run(helper, car(side, torque=2.0 if side == "left" else -2.0), **kwargs, **unknown)
    assert helper.lane_change_state == State.laneChangeStarting
    run(helper, car(side), 5, **kwargs, **unknown)
    assert helper.lane_change_state == State.laneChangeStarting, "a running change goes on"


def test_indicator_waits_a_full_second_after_the_signal_returns():
  helper = run(DesireHelper(), car("left"), 60, follow_indicator=True, left_known=False)
  run(helper, car("left"), 10, follow_indicator=True)
  assert helper.lane_change_state == State.preLaneChange
  run(helper, car("left"), 15, follow_indicator=True)
  assert helper.lane_change_state == State.laneChangeStarting
