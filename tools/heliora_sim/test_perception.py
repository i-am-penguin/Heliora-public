"""Realistic perception model checks."""
from __future__ import annotations

from tools.heliora_sim.generator import generate_scenarios, build_actor_from_config
from tools.heliora_sim.perception import RealisticPerception, pedestrian_emerged, weather_bin
from tools.heliora_sim.physics import EgoState


def test_weather_bins_and_day_ped_range():
  assert weather_bin("clear") == "day"
  assert weather_bin("night") == "night"
  assert weather_bin("sand_haze") == "haze"


def test_pedestrian_occluded_until_emerge():
  specs = {s.scenario_id: s for s in generate_scenarios(count=1000, seed=42)}
  act = build_actor_from_config(specs["pedestrians_and_urban_0001"].actors[0])
  assert not pedestrian_emerged(act)
  act.prev_d = act.d
  act.d = 1.4
  assert pedestrian_emerged(act)


def test_stock_realistic_path_does_not_see_pedestrians():
  specs = {s.scenario_id: s for s in generate_scenarios(count=1000, seed=42)}
  spec = specs["pedestrians_and_urban_0001"]
  actors = [build_actor_from_config(a) for a in spec.actors]
  ego = EgoState(s=0.0, d=0.0, v=spec.v_cruise_kph / 3.6)
  perc = RealisticPerception(weather="clear", seed=1, detector_enabled=False)
  seen = perc.observe(0.0, ego, actors, long_safety=False)
  assert not seen.present
