"""What a driver or a camera can see: range, and road users hidden behind others."""
from __future__ import annotations

from tools.heliora_sim.physics import MODEL_Y_LENGTH_M
from tools.heliora_sim.road_test.world import TALL, Actor

HIDDEN_FRACTION = 0.7  # hidden once this much of its width is covered


def visible(actor: Actor, actors: list[Actor], ego_s: float, ego_d: float, range_m: float) -> bool:
  gap = actor.gap(ego_s)
  if gap <= -MODEL_Y_LENGTH_M / 2.0 or gap > min(range_m, actor.sight_m):
    return False
  dist = max(actor.s - ego_s - actor.length / 2.0, 1.0)
  lo, hi = (actor.d - ego_d - actor.width / 2.0) / dist, (actor.d - ego_d + actor.width / 2.0) / dist
  covered = 0.0
  for other in actors:
    if other is actor or other.length < 1.5 or other.kind == "motorcycle":
      continue
    near = other.s - ego_s + other.length / 2.0 if other.kind in TALL else other.s - ego_s - other.length / 2.0
    if near < 1.0 or other.s >= actor.s - 1.0:
      continue
    olo, ohi = (other.d - ego_d - other.width / 2.0) / near, (other.d - ego_d + other.width / 2.0) / near
    covered = max(covered, min(hi, ohi) - max(lo, olo))
  return covered < HIDDEN_FRACTION * (hi - lo)
