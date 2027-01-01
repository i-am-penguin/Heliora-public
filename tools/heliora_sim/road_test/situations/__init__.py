"""The catalogue. Each situation is something different that happens on the road; its variants change speed, size or conditions."""
from __future__ import annotations

from tools.heliora_sim.road_test.situations import conditions, crossings, faults, joining, people, public, roadworks, side_traffic, traffic, trips
from tools.heliora_sim.road_test.situations.build import Situation
from tools.heliora_sim.road_test.world import Scenario

FAMILIES: dict[str, list[Situation]] = {
  "traffic": traffic.SITUATIONS,
  "joining": joining.SITUATIONS,
  "crossings": crossings.SITUATIONS,
  "people": people.SITUATIONS,
  "side_traffic": side_traffic.SITUATIONS,
  "roadworks": roadworks.SITUATIONS,
  "conditions": conditions.SITUATIONS,
  "faults": faults.SITUATIONS,
  "trips": trips.SITUATIONS,
  "public": public.SITUATIONS,
}


def all_scenarios(family: str | None = None) -> list[Scenario]:
  return [sc for name, group in FAMILIES.items() if family in (None, name) for situation in group for sc in situation.scenarios(name)]
