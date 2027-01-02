"""Pytest CI gate for the comprehensive laneless driving simulation suite."""
from tools.heliora_sim.laneless_suite import SCENARIOS, run_suite


def test_laneless_v7_suite_passes():
  # Fast 3-seed x 3-run/seed = 153-run CI gate covering all 17 scenarios
  report = run_suite(seeds=[0, 1, 2], n_per_seed=3, v7_enabled=True, workers=4)
  totals = report["totals"]
  assert len(report["scenarios"]) == len(SCENARIOS) == 17
  assert totals["collisions"] == 0, f"Zero collisions required, got: {totals}"
  assert totals["edge_departures"] == 0, f"Road-edge departures: {totals}"
  assert totals["false_brakes"] == 0, f"False brakes must be zero: {totals}"
  assert totals["p95_jerk"] <= 3.5, f"Longitudinal jerk too high: {totals}"
  for name in ("blocked_fully", "blocked_partially", "stopped_car_in_lane",
               "narrow_single_lane_yield", "night_low_light", "false_alarm_clean_road",
               "sand_drifted_edges", "faded_partial_lines"):
    sc = report["scenarios"][name]
    assert sc["avoidable_collisions"] == 0, f"{name} had avoidable collisions: {sc}"
    assert sc["false_brakes"] == 0, f"{name} had false brakes: {sc}"
