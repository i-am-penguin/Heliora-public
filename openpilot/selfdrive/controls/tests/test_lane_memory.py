from types import SimpleNamespace

import numpy as np

from openpilot.common.parameterized import parameterized
from openpilot.common.realtime import DT_CTRL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.lane_memory import BAND_LAT_ACCEL, MAX_HOLD_TIME, LaneMemory
from openpilot.selfdrive.modeld.constants import ModelConstants

T_IDXS = np.array(ModelConstants.T_IDXS)
V_EGO = 30.0
CLEAR, LOST = 0.9, 0.05


def model(lane_prob, curvature=0.0, v_ego=V_EGO, sure_for=np.inf):
  curvature = np.broadcast_to(curvature, T_IDXS.shape)
  path_std = np.where(T_IDXS <= sure_for, 0.15, 0.6)
  return SimpleNamespace(laneLineProbs=[lane_prob] * 4, position=SimpleNamespace(x=(v_ego * T_IDXS).tolist(), yStd=path_std.tolist()),
                         velocity=SimpleNamespace(x=[v_ego] * len(T_IDXS)), orientationRate=SimpleNamespace(z=(curvature * v_ego).tolist()))


def run(memory, lane_prob, seconds, wanted=0.0, path=0.0, measured=0.0, v_ego=V_EGO, allowed=True):
  """Returns the lateral acceleration steered at every control frame."""
  msg = model(lane_prob, path, v_ego)
  out = [memory.update(msg, i % 5 == 0, wanted / v_ego ** 2, measured / v_ego ** 2, v_ego, allowed) for i in range(round(seconds / DT_CTRL))]
  return np.array(out) * v_ego ** 2


class TestLaneMemory(OpenpilotTestCase):
  def setUp(self):
    super().setUp()
    self.memory = LaneMemory(DT_CTRL)

  def test_does_nothing_while_the_lines_are_clear(self):
    assert np.allclose(run(self.memory, CLEAR, 2.0, wanted=2.5), 2.5)

  @parameterized.expand([(-1.5,), (1.5,)])
  def test_limits_drift_when_the_lines_vanish(self, drift):
    run(self.memory, CLEAR, 1.0)
    held = run(self.memory, LOST, 1.5, wanted=drift)
    assert np.allclose(held, np.copysign(BAND_LAT_ACCEL, drift))

  def test_follows_the_remembered_bend(self):
    # the road was seen to bend 60 m ahead, and the model steers straight on once the lines are gone
    bend = np.where(V_EGO * T_IDXS > 60.0, 1.5 / V_EGO ** 2, 0.0)
    msg = model(CLEAR, bend)
    self.memory.update(msg, True, 0.0, 0.0, V_EGO, True)
    held = run(self.memory, LOST, 3.0, wanted=0.0)
    assert np.allclose(held[:100], 0.0)
    assert held[190] > 0.8

  def test_only_holds_the_part_of_the_path_the_model_was_sure_of(self):
    self.memory.update(model(CLEAR, sure_for=1.0), True, 0.0, 0.0, V_EGO, True)
    held = run(self.memory, LOST, 1.5, wanted=1.5)
    assert np.allclose(held[:50], BAND_LAT_ACCEL)
    assert np.allclose(held[80:], 1.5)

  def test_does_not_hold_a_path_the_model_was_never_sure_of(self):
    self.memory.update(model(CLEAR, sure_for=-1.0), True, 0.0, 0.0, V_EGO, True)
    assert np.allclose(run(self.memory, LOST, 1.5, wanted=1.5), 1.5)

  def test_steers_back_when_the_car_has_drifted(self):
    run(self.memory, CLEAR, 1.0)
    held = run(self.memory, LOST, 1.5, wanted=0.4, measured=0.4)
    assert held[0] == 0.4 or np.isclose(held[0], 0.4)
    assert held[-1] < 0.0

  def test_learns_a_steering_offset(self):
    run(self.memory, CLEAR, 30.0, measured=0.2)
    held = run(self.memory, LOST, 1.9, wanted=0.0, measured=0.2)
    assert np.allclose(held, 0.0)

  def test_gives_control_back_smoothly(self):
    run(self.memory, CLEAR, 1.0)
    held = run(self.memory, LOST, MAX_HOLD_TIME + 0.5, wanted=2.0)
    assert np.isclose(held[-1], 2.0)
    assert np.abs(np.diff(held)).max() < 0.05

  def test_releases_when_the_lines_return(self):
    run(self.memory, CLEAR, 1.0)
    run(self.memory, LOST, 1.0, wanted=1.5)
    assert np.allclose(run(self.memory, CLEAR, 0.1, wanted=1.5), 1.5)
    assert not self.memory.holding

  def test_flickering_lines_do_not_restart_the_hold(self):
    run(self.memory, CLEAR, 1.0)
    run(self.memory, LOST, 2.5, wanted=2.0)
    held = run(self.memory, 0.4, MAX_HOLD_TIME, wanted=2.0)  # too weak to trust again
    assert np.isclose(held[-1], 2.0)

  def test_never_holds_without_a_remembered_path(self):
    assert np.allclose(run(self.memory, LOST, 1.0, wanted=2.0), 2.0)

  def test_lane_change_driver_and_low_speed_forget_the_path(self):
    run(self.memory, CLEAR, 1.0)
    assert np.allclose(run(self.memory, LOST, 0.1, wanted=2.0, allowed=False), 2.0)
    assert np.allclose(run(self.memory, LOST, 0.5, wanted=2.0), 2.0)
    run(self.memory, CLEAR, 1.0, v_ego=8.0)
    assert np.allclose(run(self.memory, LOST, 0.5, wanted=2.0, v_ego=8.0), 2.0)

  def test_bad_model_output_is_not_remembered(self):
    msg = model(CLEAR)
    msg.position.x = []
    self.memory.update(msg, True, 0.0, 0.0, V_EGO, True)
    assert np.allclose(run(self.memory, LOST, 0.5, wanted=2.0), 2.0)
