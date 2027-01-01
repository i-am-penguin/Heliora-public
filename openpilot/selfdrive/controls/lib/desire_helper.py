from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.heliora.sunnypilot.auto_lane_change import AutoLaneChangeController
from openpilot.selfdrive.heliora.sunnypilot.lane_turn_desire import LaneTurnController

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

LANE_CHANGE_SPEED_MIN = 20 * CV.MPH_TO_MS
LANE_CHANGE_TIME_MAX = 10.
LANE_CHANGE_START_TIME = 0.5

class DesireHelper:
  def __init__(self):
    self.lane_change_state = LaneChangeState.off
    self.lane_change_direction = LaneChangeDirection.none
    self.lane_change_timer = 0.0
    self.prev_one_blinker = False
    self.prev_steering_pressed = False
    self.steering_pressed = False
    self.desire = log.Desire.none
    self.alc = AutoLaneChangeController(self)
    self.lane_turn = LaneTurnController()

  @staticmethod
  def get_lane_change_direction(CS):
    return LaneChangeDirection.left if CS.leftBlinker else LaneChangeDirection.right

  def update(self, carstate, lateral_active, lane_change_prob, left_multicam_blocked=False, right_multicam_blocked=False,
             auto_lane_change_dir="none", nav_desire="none", follow_indicator=False,
             left_edge=False, right_edge=False, left_lane=False, right_lane=False,
             left_known=True, right_known=True):
    """
    follow_indicator: the indicator alone starts a lane change after a second, and a turn below 20 mph (from sunnypilot).
    auto_lane_change_dir "hold" suspends that, because the indicator is for an exit, a turn of the route or a roundabout.
    left_edge, right_edge: the road ends on that side. left_lane, right_lane: there is another lane on that side.
    left_known, right_known: the car's blind spot warning for that side is arriving. Without it only a nudge starts a change.
    """
    follow_indicator = follow_indicator and auto_lane_change_dir != "hold"
    v_ego = carstate.vEgo
    one_blinker = carstate.leftBlinker != carstate.rightBlinker
    below_lane_change_speed = v_ego < LANE_CHANGE_SPEED_MIN

    # only count steering presses that start after engaging
    self.steering_pressed = lateral_active and carstate.steeringPressed and (self.steering_pressed or not self.prev_steering_pressed)
    self.prev_steering_pressed = carstate.steeringPressed

    if not lateral_active or self.lane_change_timer > LANE_CHANGE_TIME_MAX:
      self.lane_change_state = LaneChangeState.off
      self.lane_change_direction = LaneChangeDirection.none
      self.lane_change_timer = 0.0
    else:
      # UAE law: never start a lane change unless the indicator is on.
      # Heliora may announce a proposal, but steering waits for the stalk / Tesla blinker.
      if self.lane_change_state == LaneChangeState.off and one_blinker and not self.prev_one_blinker and not below_lane_change_speed:
        self.lane_change_state = LaneChangeState.preLaneChange
        self.lane_change_timer = 0.0
        # Initialize lane change direction to prevent UI alert flicker
        self.lane_change_direction = self.get_lane_change_direction(carstate)

      elif self.lane_change_state == LaneChangeState.preLaneChange:
        # Update lane change direction
        direction = self.get_lane_change_direction(carstate)
        if direction != self.lane_change_direction:
          self.alc.restart_timer()
        self.lane_change_direction = direction

        torque_applied = self.steering_pressed and \
                         ((carstate.steeringTorque > 0 and self.lane_change_direction == LaneChangeDirection.left) or
                          (carstate.steeringTorque < 0 and self.lane_change_direction == LaneChangeDirection.right))

        left_blocked = bool(carstate.leftBlindspot) or bool(left_multicam_blocked)
        right_blocked = bool(carstate.rightBlindspot) or bool(right_multicam_blocked)
        blindspot_detected = ((left_blocked and self.lane_change_direction == LaneChangeDirection.left) or
                              (right_blocked and self.lane_change_direction == LaneChangeDirection.right))

        edge_detected = ((left_edge and self.lane_change_direction == LaneChangeDirection.left) or
                         (right_edge and self.lane_change_direction == LaneChangeDirection.right))
        side_known = left_known if self.lane_change_direction == LaneChangeDirection.left else right_known
        if not side_known:
          self.alc.restart_timer()
        self.alc.update_lane_change(blindspot_detected, edge_detected, carstate.brakePressed, torque_applied)

        # One stalk tap executes a Heliora-proposed change at once. Any other needs a nudge, or a second with follow_indicator.
        proposed_match = auto_lane_change_dir in ("left", "right") and (
          (auto_lane_change_dir == "left" and self.lane_change_direction == LaneChangeDirection.left) or
          (auto_lane_change_dir == "right" and self.lane_change_direction == LaneChangeDirection.right)
        )
        by_itself = proposed_match or (follow_indicator and self.alc.auto_lane_change_allowed)
        if not one_blinker or below_lane_change_speed:
          self.lane_change_state = LaneChangeState.off
          self.lane_change_direction = LaneChangeDirection.none
          self.lane_change_timer = 0.0
        elif (torque_applied or (side_known and by_itself)) and not self.alc.lane_change_blocked:
          self.lane_change_state = LaneChangeState.laneChangeStarting
          self.lane_change_timer = 0.0

      elif self.lane_change_state == LaneChangeState.laneChangeStarting:
        self.lane_change_timer += DT_MDL
        left_blocked = bool(carstate.leftBlindspot) or bool(left_multicam_blocked)
        right_blocked = bool(carstate.rightBlindspot) or bool(right_multicam_blocked)
        abort_side = ((left_blocked and self.lane_change_direction == LaneChangeDirection.left) or
                      (right_blocked and self.lane_change_direction == LaneChangeDirection.right))
        if abort_side:
          # Tesla flagged the target side after the change started: abort back to pre-lane-change
          self.lane_change_timer = 0.0
          if one_blinker:
            self.lane_change_state = LaneChangeState.preLaneChange
            self.lane_change_direction = self.get_lane_change_direction(carstate)
          else:
            self.lane_change_state = LaneChangeState.off
            self.lane_change_direction = LaneChangeDirection.none
        elif lane_change_prob < 0.02 and self.lane_change_timer >= LANE_CHANGE_START_TIME:
          self.lane_change_timer = 0.0
          if one_blinker:
            self.lane_change_state = LaneChangeState.preLaneChange
            self.lane_change_direction = self.get_lane_change_direction(carstate)
          else:
            self.lane_change_state = LaneChangeState.off
            self.lane_change_direction = LaneChangeDirection.none

    self.prev_one_blinker = one_blinker and lateral_active

    turn = self.lane_turn.update(follow_indicator and lateral_active and self.lane_change_state != LaneChangeState.laneChangeStarting,
                                 carstate.leftBlindspot or left_multicam_blocked or left_lane,
                                 carstate.rightBlindspot or right_multicam_blocked or right_lane,
                                 carstate.leftBlinker, carstate.rightBlinker, v_ego)

    self.desire = log.Desire.none
    if self.lane_change_state == LaneChangeState.laneChangeStarting:
      if self.lane_change_direction == LaneChangeDirection.left:
        self.desire = log.Desire.laneChangeLeft
      elif self.lane_change_direction == LaneChangeDirection.right:
        self.desire = log.Desire.laneChangeRight
    elif turn == "turnLeft" or (nav_desire == "turnLeft" and self.lane_turn.turn_frames == 0):
      self.desire = log.Desire.turnLeft
    elif turn == "turnRight" or (nav_desire == "turnRight" and self.lane_turn.turn_frames == 0):
      self.desire = log.Desire.turnRight
    elif nav_desire == "keepLeft":
      self.desire = log.Desire.keepLeft
    elif nav_desire == "keepRight":
      self.desire = log.Desire.keepRight

    self.alc.update_state()
