import numpy as np

from tools.heliora_sim import ghost_swerve_scenarios as g
from tools.heliora_sim.physics import DT_SIM


def trace(marked=True):
  n = 400
  a = np.zeros((n, 9))
  a[:, 0] = np.arange(n) * DT_SIM
  a[:, 2] = 10.0
  return {"trace": a}


def smooth(n=400):
  u = np.clip((np.arange(n) * DT_SIM - 1.5) / 2.0, 0.0, 1.0)
  return u * u * (3.0 - 2.0 * u)


MARKED = next(c for c in g.CASES if c.name == "parked_cars_marked")
UNMARKED = next(c for c in g.CASES if c.name == "clean_straight_unmarked")


def test_no_movement_passes():
  r = g.score(MARKED, trace(), trace())
  assert not r["ghost_swerve"]
  assert not r["near_miss"]


def test_small_movement_is_near_miss():
  a = trace()
  a["trace"][:, 1] = 0.2 * smooth()
  r = g.score(MARKED, a, trace())
  assert not r["ghost_swerve"]
  assert r["near_miss"]


def test_lateral_swerve_fails_the_suite():
  a = trace()
  a["trace"][:, 1] = -0.4 * smooth()
  r = g.score(MARKED, a, trace())
  assert r["ghost_swerve"] and "lateral_deviation" in r["reasons"]
  still = g.score(MARKED, trace(), trace())
  rows = [dict(scenario=MARKED.name, mode="options", problems=[], **x) for x in (still, r)]
  assert g.exit_code({"summary": g.summarize(rows)}) == 1
  assert g.exit_code({"summary": g.summarize(rows[:1])}) == 0


def test_sudden_steering_and_commanded_offset_fail():
  a = trace()
  a["trace"][200:, 3] = 12.0
  assert "steering_rate" in g.score(MARKED, a, trace())["reasons"]
  a = trace()
  a["trace"][:, 5] = 0.4
  assert "commanded_offset" in g.score(MARKED, a, trace())["reasons"]
  a = trace()
  a["trace"][:, 4] = 2.0 * smooth()
  assert "lateral_acceleration" in g.score(MARKED, a, trace())["reasons"]


def test_clean_unmarked_allows_only_gradual_move_right():
  a = trace()
  a["trace"][:, 1] = -1.0 * smooth()
  assert not g.score(UNMARKED, a, None)["ghost_swerve"]
  a["trace"][300:, 1] += 0.5
  assert g.score(UNMARKED, a, None)["ghost_swerve"]


def test_phantom_scenarios_cover_one_to_five_frames():
  covered = set()
  for seed in (1, 2, 3):
    for case in g.CASES:
      scene = g.build(case, seed)
      ref = g.build(case, seed, reference=True)
      assert not ref.bursts and not ref.sc.actors
      assert ref.sc.v_kph == scene.sc.v_kph
      for b in scene.bursts:
        assert 0 <= b["f0"] < b["f1"] <= round(case.duration / 0.05)
      if case.kind == "phantom":
        covered.update(b["f1"] - b["f0"] for b in scene.bursts)
  assert covered == {1, 2, 3, 4, 5}


def test_error_fails_the_suite():
  row = {"scenario": MARKED.name, "mode": "options", "ghost_swerve": False, "error": "broken", "problems": ["error"]}
  assert g.exit_code({"summary": g.summarize([row])}) == 2
