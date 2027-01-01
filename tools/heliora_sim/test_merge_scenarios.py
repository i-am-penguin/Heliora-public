"""Merging and lane changes in traffic, closed loop. All scenarios: python -m tools.heliora_sim.merge_scenarios"""
import pytest

from tools.heliora_sim.merge_scenarios import run_one

CLEAN = [
  ("change_empty_90", "shipped", True), ("change_car_beside_leaves_120", "shipped", True), ("change_signal_comes_back_90", "shipped", True),
  ("change_signal_missing_90", "shipped", False), ("change_signal_frozen_90", "shipped", False), ("change_signal_frozen_120", "detector", False),
  ("lane_ends_empty_120", "shipped", True), ("lane_ends_car_beside_60", "detector", True), ("lane_ends_slow_ahead_90", "detector", True),
  ("change_dense_queue_90", "detector", None), ("join_empty_100", "detector", True), ("join_truck_ahead_100", "detector", True),
]


@pytest.mark.parametrize("name, mode, changed", CLEAN)
def test_clean(name, mode, changed):
  out = run_one((name, mode))
  assert out.problems == []
  assert changed is None or out.changed is changed


@pytest.mark.parametrize("name", ["lane_ends_queue_90", "join_truck_ahead_120", "join_queue_100"])
def test_hard_ones_end_without_a_crash(name):
  out = run_one((name, "shipped"))
  assert not out.collision and not out.lane_departure and out.max_decel < 3.0


def test_joins_at_the_speed_of_the_road():
  assert run_one(("join_empty_100", "detector")).v_at_merge_kph > 95.0


def test_leaves_no_speed_limit_behind():
  from openpilot.common.params import Params
  run_one(("join_empty_100", "detector"))
  assert not Params().get("HelioraUAEFusedLimitKph")
