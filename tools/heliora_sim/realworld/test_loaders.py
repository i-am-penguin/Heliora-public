#!/usr/bin/env python3
"""Smoke-test real-log loaders against whatever public data is already on disk."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from tools.heliora_sim.realworld.catalog import inventory
from tools.heliora_sim.realworld.loaders.argoverse2 import discover_av2
from tools.heliora_sim.realworld.loaders.comma import discover_comma2k19, discover_tesla
from tools.heliora_sim.realworld.loaders.interaction import discover_interaction
from tools.heliora_sim.realworld.loaders.nuplan import discover_nuplan
from tools.heliora_sim.realworld.loaders.nuscenes import discover_nuscenes
from tools.heliora_sim.realworld.loaders.waymo import discover_waymo
from tools.heliora_sim.realworld.scene import RealScene


def _check(scene: RealScene) -> None:
  assert scene.length_m > 10.0, scene.scene_id
  s, d, h = scene.project(float(scene.ego_xy[0, 0]), float(scene.ego_xy[0, 1]))
  assert s >= -1.0
  road = scene.to_road()
  assert road.total_length_m > 10.0


def main() -> int:
  inv = inventory()
  print("files", inv["files"])
  tesla = discover_tesla()
  comma = discover_comma2k19(limit=4)
  av2 = discover_av2(limit=4)
  nuplan = discover_nuplan(limit_db=2, windows_per_db=1)
  waymo = discover_waymo()
  nuscenes = discover_nuscenes()
  interaction = discover_interaction(limit=4)
  loaded = tesla + comma + av2 + nuplan + waymo[:4] + nuscenes[:4] + interaction
  assert tesla, "tesla process-replay scenes missing"
  assert comma, "comma2k19 scenes missing"
  assert av2, "argoverse2 scenes missing"
  assert nuplan, "nuplan scenes missing"
  for sc in loaded:
    _check(sc)
  print(
    "loader smoke PASS "
    f"tesla={len(tesla)} comma={len(comma)} av2={len(av2)} nuplan={len(nuplan)} "
    f"waymo={len(waymo)} nuscenes={len(nuscenes)} interaction={len(interaction)}"
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
