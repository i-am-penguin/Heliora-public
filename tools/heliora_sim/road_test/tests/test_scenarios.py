"""One test per scenario. A scenario fails when the car does something worse than what known_problems.json lists for it.

A problem that is already listed shows up as a skipped test, so that it stays visible without blocking other work. After a
fix, run `python tools/heliora_sim/road_test/run.py --record` and the test guards the better result.
"""
import json
import unittest

from tools.heliora_sim.road_test.run import KNOWN, OPTION_FAMILIES, run_named
from tools.heliora_sim.road_test.situations import all_scenarios

IMPACT_SLACK_KPH = 10


def check(test: unittest.TestCase, name: str, known: dict, options_on: bool) -> None:
  row = run_named((name, options_on, 0))
  car, listed = row["car"], known.get(name, {"problems": [], "impact_kph": 0})
  worse = sorted(set(row["problems"]) - set(listed["problems"]))
  hit = f"hit {car['collision']} at {car['impact_kph']:.0f} km/h ({row['cause']})" if car["collision"] else ""
  test.assertFalse(worse, f"{name}: new problem {', '.join(worse)} {hit}")
  if "collision" in row["problems"]:
    test.assertLessEqual(car["impact_kph"], listed["impact_kph"] + IMPACT_SLACK_KPH, f"{name}: a harder collision than before, {hit}")
  if row["problems"]:
    test.skipTest(f"known problem: {', '.join(row['problems'])} {hit}")


class TestAsShipped(unittest.TestCase):
  """Every scenario with the settings that the car ships with."""


class TestWithOptions(unittest.TestCase):
  """People, side traffic and public tests, with the detector, the longitudinal safety option and the lateral buffer on."""


def _add_tests() -> None:
  known = json.loads(KNOWN.read_text())
  for sc in all_scenarios():
    modes = [(TestAsShipped, "shipped", False)]
    if sc.family in OPTION_FAMILIES:
      modes.append((TestWithOptions, "options", True))
    for cls, mode, options_on in modes:
      def test(self, name=sc.name, listed=known[mode], options_on=options_on):
        check(self, name, listed, options_on)
      test.__doc__ = sc.about
      setattr(cls, f"test_{sc.family}__{sc.name}", test)


_add_tests()

if __name__ == "__main__":
  unittest.main()
