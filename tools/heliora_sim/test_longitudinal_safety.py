"""Closed-loop checks that Heliora longitudinal safety fixes the known failure families."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import is_physically_unstoppable
from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.generator import generate_scenarios
from tools.heliora_sim.gpu_harness.backend import run_controls_full_scenario
from tools.heliora_sim.openscenario import load_xosc_directory
from tools.heliora_sim.physics import MODEL_Y_LENGTH_M


def _specs():
  specs = {s.scenario_id: s for s in generate_scenarios(count=1000, seed=42)}
  for s in load_xosc_directory(REPO_ROOT / "tools" / "heliora_sim" / "xosc_samples"):
    specs[s.scenario_id] = s
  return specs


def test_pedestrian_and_cut_in_and_xosc_failures_are_resolved():
  stack = load_branch_stack()
  assert stack.long_safety_supported
  specs = _specs()
  ids = [
    "pedestrians_and_urban_0001",
    "pedestrians_and_urban_0004",
    "aggressive_cut_ins_0001",
    "aggressive_cut_ins_0016",
    "aggressive_cut_ins_0039",
    "xosc_dubai_night_pedestrian",
    "xosc_uae_highway_cut_in",
  ]
  for sid in ids:
    result = run_controls_full_scenario(specs[sid], stack, perception="perfect")
    assert result["status"] != "FAIL", f"{sid} still FAIL: {result['notes']}"
    assert result["min_gap_m"] is None or result["min_gap_m"] >= 0.0


def test_high_speed_stalled_failures_are_physically_unstoppable():
  specs = _specs()
  for sid in (
    "stalled_and_lead_braking_0004",
    "stalled_and_lead_braking_0030",
    "stalled_and_lead_braking_0077",
  ):
    sp = specs[sid]
    actor = sp.actors[0]
    gap = actor.s0 - (MODEL_Y_LENGTH_M / 2.0 + actor.length_m / 2.0)
    v = sp.v_cruise_kph / 3.6
    assert is_physically_unstoppable(v, gap, v_lead=0.0), (
      f"{sid} gap={gap:.1f} m at {sp.v_cruise_kph:.1f} km/h should be unstoppable at Tesla -3.48 m/s^2"
    )


if __name__ == "__main__":
  test_pedestrian_and_cut_in_and_xosc_failures_are_resolved()
  test_high_speed_stalled_failures_are_physically_unstoppable()
  print("LONGITUDINAL SAFETY SIM CHECKS PASSED")
