#!/usr/bin/env python3
"""Drive the catalogue and write a report.

  python tools/heliora_sim/road_test/run.py                      every scenario, settings as shipped
  python tools/heliora_sim/road_test/run.py --mode options       with the options that are off by default
  python tools/heliora_sim/road_test/run.py --mode detector      with only the object detector
  python tools/heliora_sim/road_test/run.py --only cut_in -v     scenarios whose name contains cut_in, one line each
  python tools/heliora_sim/road_test/run.py --record             update known_problems.json, which the tests compare with; takes --only
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tools.heliora_sim.road_test.situations import all_scenarios

KNOWN = Path(__file__).with_name("known_problems.json")
MODES: dict[str, tuple[str, ...]] = {  # the families to test in each mode, those that its options are meant for
  "shipped": (), "detector": ("people", "roadworks"), "options": ("people", "side_traffic", "public", "roadworks"),
}
RECORD_SEEDS = (0, 1, 2)  # a problem that only shows up with some camera noise is a known problem too

_stack = None


def run_named(job: tuple[str, str, int]) -> dict:
  """Run one scenario in this process, which keeps its controllers loaded and has its own settings."""
  from tools.heliora_sim.branch_hooks import load_branch_stack
  from tools.heliora_sim.road_test.car import use_private_params
  from tools.heliora_sim.road_test.drive import run

  global _stack
  name, mode, seed = job
  if _stack is None:
    use_private_params()
    _stack = load_branch_stack()
  scenario = next(sc for sc in all_scenarios() if sc.name == name)
  scenario.seed = seed
  return run(scenario, _stack, mode).row()


def run_many(names: list[str], mode: str = "shipped", workers: int | None = None, seed: int = 0) -> list[dict]:
  with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
    return list(pool.map(run_named, [(n, mode, seed) for n in names], chunksize=2))


def record(only: str, workers: int | None) -> None:
  known: dict[str, dict[str, dict]] = json.loads(KNOWN.read_text()) if KNOWN.exists() else {}
  for mode, families in MODES.items():
    current = [sc for sc in all_scenarios() if not families or sc.family in families]
    names = [sc.name for sc in current if only in sc.name or only == sc.family]
    keep = {sc.name for sc in current} - set(names)
    found = {name: entry for name, entry in known.get(mode, {}).items() if name in keep}
    for seed in RECORD_SEEDS:
      for r in run_many(names, mode, workers, seed):
        if r["problems"]:
          entry = found.setdefault(r["name"], {"problems": [], "impact_kph": 0})
          entry["problems"] = sorted({*entry["problems"], *r["problems"]})
          if r["car"]["collision"]:
            entry["impact_kph"] = max(entry["impact_kph"], round(r["car"]["impact_kph"]))
            entry["cause"] = r["cause"]
    known[mode] = dict(sorted(found.items()))
  KNOWN.write_text(json.dumps(known, indent=1) + "\n")


def totals(rows: list[dict]) -> dict:
  """The car and the skilled driver. The driver model says nothing about comfort, only when a hit can be avoided."""
  car, human = ([r[who] for r in rows] for who in ("car", "human"))
  free = [x for x in car if not x["collision"]]

  def common(d: list[dict]) -> dict:
    return {
      "collisions": sum(bool(x["collision"]) and not x["hit_from_behind"] for x in d),
      "brake_after_s": round(float(np.median([x["brake_t"] for x in d if x["brake_t"] is not None] or [np.nan])), 2),
    }

  comfort = {
    "harsh_brakes": sum(x["harsh_brakes"] for x in car),
    "over_iso_comfort": sum(x["over_iso"] for x in car),
    "brake_pulses": sum(x["pulses"] for x in car),
    "jerk_p95": round(float(np.percentile([x["max_jerk"] for x in free], 95)), 2) if free else None,
    "decel_p95": round(float(np.percentile([x["max_decel"] for x in free], 95)), 2) if free else None,
  }
  return {
    "scenarios": len(rows), "passed": sum(not r["problems"] for r in rows), "problems": dict(Counter(p for r in rows for p in r["problems"])),
    "collision_causes": dict(Counter(r["cause"] for r in rows if "collision" in r["problems"])),
    "unavoidable": sum(r["unavoidable"] for r in rows), "lane_departures": sum(r["car"]["lane_departure"] for r in rows),
    "car": common(car) | comfort, "skilled_driver": common(human),
  }


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--only", default="", help="part of a scenario name or a family")
  p.add_argument("--mode", default="shipped", choices=MODES)
  p.add_argument("--workers", type=int)
  p.add_argument("--record", action="store_true")
  p.add_argument("--out", type=Path, help="write every result to this JSON file")
  p.add_argument("-v", "--verbose", action="store_true")
  p.add_argument("--early-roadworks", action="store_true", help="enable optional early roadworks slowing in detector and options modes")
  p.add_argument("--seed", type=int, default=0, help="camera noise seed")
  args = p.parse_args()
  if args.early_roadworks:
    os.environ["HELIORA_ROAD_TEST_EARLY_ROADWORKS"] = "1"

  if args.record:
    record(args.only, args.workers)
    return 0
  names = [sc.name for sc in all_scenarios() if args.only in sc.name or args.only == sc.family]
  rows = run_many(names, args.mode, args.workers, seed=args.seed)
  for r in rows:
    if r["problems"] or args.verbose:
      c = r["car"]
      hit = f"hit {c['collision']} at {c['impact_kph']:.0f} km/h ({r['cause']})" if c["collision"] else ""
      print(f"{'FAIL' if r['problems'] else 'ok  '} {r['name']:<48} {','.join(r['problems']):<28} {hit}")
  print(json.dumps(totals(rows), indent=2))
  if args.out:
    args.out.write_text(json.dumps({"totals": totals(rows), "rows": rows}, indent=1))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
