"""Unit and integration tests for Heliora full-coverage simulator (sim/full)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from tools.heliora_sim.generator import (
  CATEGORIES,
  EnvironmentConfig,
  MountConfig,
  generate_scenarios,
  load_scenarios_jsonl,
  save_scenarios_jsonl,
  to_carla_config,
  to_metadrive_config,
)
from tools.heliora_sim.gpu_harness.backend import detect_gpu_capabilities
from tools.heliora_sim.gpu_harness.cameras import (
  TESLA_HW4_CAMERA_RIG,
  MultiCamPublisher,
  apply_visual_conditions,
  comma_camera_specs,
)
from tools.heliora_sim.openscenario import load_xosc_directory


def test_procedural_generator_coverage_and_determinism() -> None:
  s1 = generate_scenarios(count=120, seed=42)
  s2 = generate_scenarios(count=120, seed=42)
  assert len(s1) == 120
  assert [x.to_dict() for x in s1] == [x.to_dict() for x in s2], "Generator must be deterministic"
  cats = {x.category for x in s1}
  assert cats == set(CATEGORIES), f"Missing categories: {set(CATEGORIES) - cats}"

  with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "scenarios.jsonl"
    save_scenarios_jsonl(s1[:24], str(p))
    loaded = load_scenarios_jsonl(str(p))
    assert len(loaded) == 24
    assert loaded[0].to_dict() == s1[0].to_dict()
    for sp in loaded:
      md = to_metadrive_config(sp)
      ca = to_carla_config(sp)
      assert md["scenario_id"] == sp.scenario_id
      assert ca["scenario_id"] == sp.scenario_id
      assert 2 <= md["map_config"]["lane_num"] <= 6


def test_openscenario_importer() -> None:
  xosc_dir = REPO_ROOT / "tools" / "heliora_sim" / "xosc_samples"
  specs = load_xosc_directory(xosc_dir)
  assert len(specs) == 3, f"Expected 3 sample .xosc scenarios, got {len(specs)}"
  by_id = {s.scenario_id: s for s in specs}
  assert "xosc_uae_highway_cut_in" in by_id
  assert by_id["xosc_uae_highway_cut_in"].actors[0].behavior == "cut_in"
  assert by_id["xosc_uae_sand_stalled"].env.weather == "sand_haze"
  assert by_id["xosc_uae_sand_stalled"].actors[0].behavior == "stalled"
  assert by_id["xosc_dubai_night_pedestrian"].env.weather == "night"
  assert by_id["xosc_dubai_night_pedestrian"].actors[0].kind == "pedestrian"


def test_gpu_camera_rig_and_visual_conditions() -> None:
  assert len(TESLA_HW4_CAMERA_RIG) == 5
  road, wide = comma_camera_specs(MountConfig(pitch_deg=6.0, yaw_deg=-2.0, lateral_offset_m=0.25))
  assert road.fov_deg == 40.0 and wide.fov_deg == 120.0
  assert road.pos_xyz[0] == 0.25 and road.hpr_deg == (-2.0, 6.0, 0.0)

  frame = np.full((64, 96, 3), 140, dtype=np.uint8)
  for wx in ("clear", "sand_haze", "sandstorm", "night", "dawn_glare", "sunset_glare", "desert_fog"):
    env = EnvironmentConfig(
      weather=wx,
      visibility_m=90.0 if wx in ("sandstorm", "desert_fog") else 300.0,
      sun_glare_intensity=0.8 if "glare" in wx else 0.0,
      lane_marking_wear=0.6,
      ambient_lux=0.1 if wx == "night" else 0.9,
    )
    out = apply_visual_conditions(frame, env, frame_idx=3)
    assert out.shape == frame.shape and out.dtype == np.uint8

  pub = MultiCamPublisher(enabled=True)
  pub.publish_step(1.0, {"tesla_left_repeater": (960, 1280, 3)}, [{"id": "adj", "d": 3.2}])
  assert pub.frames_published == 1
  pub.close()

  caps = detect_gpu_capabilities()
  assert caps["recommended_backend"] in ("controls", "metadrive", "carla")


def test_resumable_batch_runner() -> None:
  with tempfile.TemporaryDirectory() as td:
    cmd = [
      sys.executable,
      str(REPO_ROOT / "tools" / "heliora_sim" / "batch_runner.py"),
      "--branch", "test-resume",
      "--target-repo", str(REPO_ROOT),
      "--out-dir", td,
      "--count", "12",
      "--no-core",
      "--backend", "controls",
      "--workers", "2",
    ]
    subprocess.run(cmd, check=True)
    report1 = json.loads((Path(td) / "test-resume_report.json").read_text())
    assert report1["summary"]["total"] == 15
    assert (Path(td) / "test-resume_report.html").exists()
    assert (Path(td) / "test-resume_report.md").exists()

    subprocess.run(cmd + ["--resume"], check=True)
    report2 = json.loads((Path(td) / "test-resume_report.json").read_text())
    assert report2["summary"] == report1["summary"]
    assert [r["scenario"] for r in report2["results"]] == [r["scenario"] for r in report1["results"]]


if __name__ == "__main__":
  test_procedural_generator_coverage_and_determinism()
  test_openscenario_importer()
  test_gpu_camera_rig_and_visual_conditions()
  test_resumable_batch_runner()
  print("ALL SIM/FULL TESTS PASSED!")
