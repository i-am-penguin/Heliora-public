from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from tools.heliora_sim.road_test.world import KPH, Action, Actor, Scenario, Trigger

Steps = list[tuple[Trigger, Action]]


@dataclass
class Situation:
  name: str
  about: str
  make: Callable[..., dict[str, Any]]  # variant settings -> Scenario fields
  variants: dict[str, dict[str, Any]]

  def scenarios(self, family: str) -> list[Scenario]:
    return [Scenario(self.name, label, family, self.about, **self.make(**settings)) for label, settings in self.variants.items()]


def user(name: str, gap: float, kph: float, d: float = 0.0, steps: Steps | None = None, kind: str = "car", **kw: Any) -> Actor:
  """A road user at a bumper-to-bumper gap, speed in km/h, d metres to the left of our lane centre."""
  return Actor(name, gap, kph * KPH, d, list(steps or []), kind, **kw)


def headway(kph: float, seconds: float = 1.6) -> float:
  """The gap to a lead that is being followed normally."""
  return 6.0 + kph * KPH * seconds
