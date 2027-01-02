import math
from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.controls.lib.free_road_speed import GAS_PAUSE, NO_LIMIT, STOP_MAX_DECEL, FreeRoadSpeed
from openpilot.selfdrive.heliora.road_vision import DISTANCES

DT = 0.05


def model(line_prob=0.1, lead=None):
  x = np.linspace(0.0, 100.0, 33)
  leads = [] if lead is None else [SimpleNamespace(prob=0.9, x=[lead], y=[0.0])]
  return SimpleNamespace(laneLineProbs=[0.0, line_prob, 0.0, 0.0], leadsV3=leads, position=SimpleNamespace(x=x, y=np.zeros(33)))


def limit(planner, v=8.0, width=8.0, clear_to=36.0, by_object=True, seconds=2.0, seen=True, line_prob=0.1, lead=None, gas=False):
  """Stands still on the road at a given speed, which is enough to see what it asks for."""
  for i in range(int(seconds / DT)):
    if i % 10 == 0:
      side = np.full(len(DISTANCES), 0.5 * width if seen else math.nan)
      planner.add_scan(DISTANCES, -side, side, clear_to, by_object and clear_to < DISTANCES[-1], 0.5, v)
      planner.travelled -= 0.5 * v  # what stands there stays as far away
      planner.looks = [(age, at - 0.5 * v, *rest) for age, at, *rest in planner.looks]
    accel = planner.update(model(line_prob, lead), v, gas)
  return accel


def test_free_road_has_no_limit():
  assert limit(FreeRoadSpeed(DT)) == NO_LIMIT


def test_slows_for_a_tight_gap_only_when_too_fast():
  assert limit(FreeRoadSpeed(DT), v=10.0, width=2.8) < -0.7
  assert limit(FreeRoadSpeed(DT), v=4.0, width=2.8) == NO_LIMIT


def test_lane_lines_and_the_car_ahead_leave_it_to_the_others():
  assert limit(FreeRoadSpeed(DT), v=10.0, width=2.8, line_prob=0.9) == NO_LIMIT
  assert limit(FreeRoadSpeed(DT), v=10.0, clear_to=20.0, lead=22.0) == NO_LIMIT


def test_stops_for_what_stands_in_the_way_and_waits():
  planner = FreeRoadSpeed(DT)
  assert -STOP_MAX_DECEL <= limit(planner, v=8.0, clear_to=20.0) < -1.0
  assert limit(planner, v=0.0, clear_to=6.0) < 0.0 and planner.should_stop
  assert limit(planner, v=0.0, clear_to=0.0) < 0.0 and planner.should_stop  # too close to be seen
  assert limit(planner, v=0.0, seconds=3.0) == NO_LIMIT and not planner.should_stop


def test_a_change_of_the_ground_never_stops_the_car():
  planner = FreeRoadSpeed(DT)
  assert limit(planner, v=9.0, clear_to=12.0, by_object=False) >= -1.0
  assert limit(planner, v=4.5, clear_to=12.0, by_object=False, seconds=3.0) == NO_LIMIT


def test_one_bad_look_is_ignored():
  planner = FreeRoadSpeed(DT)
  limit(planner)
  assert limit(planner, clear_to=12.0, seconds=0.45) == NO_LIMIT


def test_open_area_at_a_moderate_speed():
  assert limit(FreeRoadSpeed(DT), v=14.0, seen=False) < -0.7
  assert limit(FreeRoadSpeed(DT), v=8.0, seen=False) == NO_LIMIT


def test_the_gas_pedal_wins():
  planner = FreeRoadSpeed(DT)
  limit(planner, v=1.0, clear_to=7.0)
  assert limit(planner, v=1.0, clear_to=7.0, seconds=0.1, gas=True) == NO_LIMIT
  assert limit(planner, v=1.0, clear_to=7.0, seconds=GAS_PAUSE - 1.0) == NO_LIMIT


def test_v7_wide_road_no_false_brake():
  # Empty 9 m road within sight-distance speed (45 km/h = 12.5 m/s) has no braking
  planner = FreeRoadSpeed(DT, v7_enabled=True)
  assert limit(planner, v=12.5, width=9.0) == NO_LIMIT
  # Above unmarked 36 m sight-distance speed (68 km/h = 19 m/s), gently glides without false brake (< -1.0)
  planner2 = FreeRoadSpeed(DT, v7_enabled=True)
  assert -1.0 <= limit(planner2, v=19.0, width=9.0) < -0.3


def test_v7_evasive_steer_requires_confirmed_threat_and_clear_space():
  planner = FreeRoadSpeed(DT, v7_enabled=True)
  side = np.full(len(DISTANCES), 4.5)
  # Warm up scans so road edges (-4.5, +4.5) are known
  for i in range(int(1.2 / DT)):
    if i % 10 == 0:
      planner.add_scan(DISTANCES, -side, side, 36.0, False, 0.5, 12.0)
    planner.update(model(), 12.0)
  # Single phantom frame must NOT trigger evasive steer (zero ghost swerve)
  phantom = SimpleNamespace(trackId=99, x=10.0, y=0.0, vx=0.0, width=2.0, prob=0.9, kind="vehicle")
  planner.update_tracks([phantom])
  planner.update(model(), 12.0)
  assert planner.evasive_lat_accel == 0.0
  # Confirmed 3-hit in-path obstacle at 10 m with verified clear space to the left steers left smoothly
  for _ in range(3):
    planner.update_tracks([SimpleNamespace(trackId=99, x=10.0, y=0.4, vx=0.0, width=2.0, prob=0.9, kind="vehicle")])
    planner.update(model(), 12.0)
  assert -1.35 <= planner.evasive_lat_accel < -0.5


def test_v7_high_speed_blocked_stops():
  # Above 72 km/h (22 m/s), v7 still brakes for a confirmed stationary blockage
  planner = FreeRoadSpeed(DT, v7_enabled=True)
  s, v, obs_s, accel = 0.0, 22.0, 50.0, NO_LIMIT
  for i in range(int(2.0 / DT)):
    if i % 10 == 0:
      side = np.full(len(DISTANCES), 4.0)
      clear_to = max(6.0, min(36.0, obs_s - s))
      planner.add_scan(DISTANCES, -side, side, clear_to, clear_to < 34.0, 0.5, v)
    accel = planner.update(model(), v)
    s += v * DT
  assert accel < -2.0


def test_v7_sight_distance_slows_at_night_without_stopping():
  # Moving 24 m headlight horizon (clear_to constant in ego frame, not object) slows gently
  planner = FreeRoadSpeed(DT, v7_enabled=True)
  for i in range(int(3.0 / DT)):
    if i % 10 == 0:
      side = np.full(len(DISTANCES), 4.0)
      planner.add_scan(DISTANCES, -side, side, 24.0, False, 0.5, 16.0)
    accel = planner.update(model(), 16.0)
  assert -1.0 <= accel < -0.3
  assert not planner.should_stop


def test_v7_detector_track_brakes_early():
  planner = FreeRoadSpeed(DT, v7_enabled=True)
  track = SimpleNamespace(trackId=1, x=40.0, y=0.0, vx=0.0, width=2.0, prob=0.9, kind="vehicle")
  accel = NO_LIMIT
  for i in range(int(1.5 / DT)):
    planner.update_tracks([track])
    if i % 10 == 0:
      side = np.full(len(DISTANCES), 4.0)
      planner.add_scan(DISTANCES, -side, side, 36.0, False, 0.5, 15.0)
    accel = planner.update(model(), 15.0)
  assert -3.5 <= accel < -1.0
