"""Vehicles beside the car: how much room it makes, how smoothly, and whether it stays in the lane."""
import numpy as np

from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase
from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.physics import DEFAULT_LANE_WIDTH_M
from tools.heliora_sim.realworld.closed_loop import LANE_HALF_MARGIN_M, RealRunSpec, run_real_scene
from tools.heliora_sim.realworld.scene import AgentTrack, RealScene

DURATION = 20.0


def neighbor(side: int, speed: float, kind: str, drift: float, start_m: float = 0.0) -> AgentTrack:
  """Drives beside the car. From 5 s it moves drift meters towards the car over 3 s, stays 4 s and goes back."""
  t = np.linspace(0.0, DURATION, 201)
  y = side * (DEFAULT_LANE_WIDTH_M - drift * np.interp(t, [5.0, 8.0, 12.0, 15.0], [0.0, 1.0, 1.0, 0.0]))
  length, width = (16.5, 2.55) if kind == "truck" else (4.6, 1.9)
  return AgentTrack(agent_id=f"{kind}_{side}", t=t, x=start_m + speed * t, y=y, yaw=np.zeros_like(t), v=np.full_like(t, speed),
                    length_m=length, width_m=width, kind="car")


def drive(stack, speed_kph: float, neighbors: list[AgentTrack]) -> dict:
  speed = speed_kph / 3.6
  x = np.arange(0.0, speed * DURATION * 1.5, 4.0)
  scene = RealScene(
    scene_id="side_traffic", source="side_traffic", duration_s=DURATION,
    centerline_xy=np.column_stack((x, np.zeros_like(x))),
    ego_t=np.array([0.0, DURATION]), ego_xy=np.array([[0.0, 0.0], [1.0, 0.0]]), ego_yaw=np.zeros(2), ego_v=np.array([speed, speed]),
    agents=neighbors,
  )
  spec = RealRunSpec(scene, scene.scene_id, duration_s=DURATION, reactive=False, use_video=False, v_cruise_kph=speed_kph)
  return run_real_scene(spec, stack)


class TestSideTraffic(OpenpilotTestCase):
  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.stack = load_branch_stack()

  @parameterized.expand([(side, kph) for side in (-1, 1) for kph in (60.0, 130.0)])
  def test_makes_room_for_a_drifting_truck(self, side, kph):
    row = drive(self.stack, kph, [neighbor(side, kph / 3.6, "truck", drift=1.0)])
    assert row["collisions"] == 0 and row["lane_departures"] == 0
    assert row["min_adjacent_lat_gap_m"] > 0.65  # 0.39 m without the shift
    assert 0.40 <= row["max_lateral_buffer_m"] <= 0.50
    assert row["lat_dev_max_m"] < LANE_HALF_MARGIN_M - 0.25
    assert row["lat_jerk_rms_mps3"] < 0.5

  def test_moves_a_little_for_a_truck_that_keeps_its_lane(self):
    row = drive(self.stack, 100.0, [neighbor(1, 100.0 / 3.6, "truck", drift=0.0)])
    assert 0.25 <= row["max_lateral_buffer_m"] <= 0.35
    assert row["lane_departures"] == 0

  def test_stays_centered_between_two_vehicles(self):
    row = drive(self.stack, 100.0, [neighbor(side, 100.0 / 3.6, "truck", drift=0.0) for side in (-1, 1)])
    assert row["max_lateral_buffer_m"] == 0.0


if __name__ == "__main__":
  stack = load_branch_stack()
  for kind in ("car", "truck"):
    for drift in (0.0, 0.6, 1.0):
      rows = [drive(stack, kph, [neighbor(side, kph / 3.6, kind, drift)]) for side in (-1, 1) for kph in (60.0, 100.0, 130.0)]
      print(kind, drift, {k: round(float(np.mean([r[k] for r in rows])), 3)
                          for k in ("min_adjacent_lat_gap_m", "max_lateral_buffer_m", "lat_dev_max_m", "lat_jerk_rms_mps3", "lane_departures")})
