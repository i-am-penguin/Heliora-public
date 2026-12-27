#!/usr/bin/env python3
"""Batch closed-loop evaluation of real driving logs: Heliora vs stock openpilot."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.realworld.catalog import discover_all, inventory
from tools.heliora_sim.realworld.closed_loop import RealRunSpec, apply_stock_baseline, build_uae_variants, run_real_scene
from tools.heliora_sim.realworld.loaders.common import DATA_ROOT


def _by_source(rows: list[dict]) -> dict:
  grouped: dict[str, list[dict]] = {}
  for r in rows:
    grouped.setdefault(r.get("source", "unknown"), []).append(r)
  return {src: _aggregate(items) for src, items in sorted(grouped.items())}


def _stratified(scenes, per_source: int, limit: int):
  buckets: dict[str, list] = {}
  for sc in scenes:
    buckets.setdefault(sc.source, []).append(sc)
  picked = []
  for src in sorted(buckets):
    picked.extend(buckets[src][:per_source])
  if len(picked) < limit:
    seen = {id(s) for s in picked}
    for sc in scenes:
      if id(sc) not in seen:
        picked.append(sc)
      if len(picked) >= limit:
        break
  return picked[:limit]


def _aggregate(rows: list[dict]) -> dict:
  if not rows:
    return {"n": 0}
  n = len(rows)
  return {
    "n": n,
    "collisions": int(sum(r["collisions"] for r in rows)),
    "lane_departures": int(sum(r["lane_departures"] for r in rows)),
    "disengagements": int(sum(r["disengagements"] for r in rows)),
    "pass": int(sum(1 for r in rows if r["status"] == "PASS")),
    "warn": int(sum(1 for r in rows if r["status"] == "WARN")),
    "fail": int(sum(1 for r in rows if r["status"] == "FAIL")),
    "lat_dev_max_mean_m": round(sum(r["lat_dev_max_m"] for r in rows) / n, 4),
    "lat_dev_rms_mean_m": round(sum(r["lat_dev_rms_m"] for r in rows) / n, 4),
    "progress_mean": round(sum(r["progress"] for r in rows) / n, 3),
    "min_ttc_s": min((r["min_ttc_s"] for r in rows if r["min_ttc_s"] is not None), default=None),
  }


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--data-root", default=str(DATA_ROOT))
  p.add_argument("--limit", type=int, default=80)
  p.add_argument("--per-source", type=int, default=8, help="base scenes taken from each dataset")
  p.add_argument("--duration", type=float, default=10.0)
  p.add_argument("--uae-subset", type=int, default=8, help="scenes that also get UAE stress variants")
  p.add_argument("--stack", choices=["heliora", "stock", "both"], default="both")
  p.add_argument("--inventory-only", action="store_true")
  p.add_argument("--out", default="sim_reports_realworld")
  args = p.parse_args()

  root = Path(args.data_root)
  inv = inventory(root, parse_scenes=False)
  out_dir = Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "inventory.json").write_text(json.dumps(inv, indent=2))
  print(json.dumps({"files": inv["files"], "commavq": inv["commavq"]}, indent=2))
  if args.inventory_only:
    return 0

  scenes = _stratified(discover_all(root), args.per_source, args.limit)
  specs: list[RealRunSpec] = []
  for i, sc in enumerate(scenes):
    specs.append(RealRunSpec(sc, f"{sc.scene_id}__base", duration_s=args.duration, reactive=True, use_video=False))
    if i < args.uae_subset:
      for v in build_uae_variants(sc):
        v.duration_s = args.duration
        v.use_video = sc.video_path is not None and v.weather != "clear"
        specs.append(v)

  results = {"heliora": [], "stock": []}
  t0 = time.time()
  stacks = []
  if args.stack in ("heliora", "both"):
    stacks.append("heliora")
  if args.stack in ("stock", "both"):
    stacks.append("stock")

  for stack_name in stacks:
    stack = load_branch_stack()
    if stack_name == "stock":
      apply_stock_baseline(stack)
    for spec in specs:
      try:
        row = run_real_scene(spec, stack)
      except Exception as exc:
        row = {
          "scenario": spec.name, "source": spec.scene.source, "scene_id": spec.scene.scene_id,
          "collisions": 0, "lane_departures": 0, "disengagements": 1, "status": "FAIL",
          "lat_dev_max_m": 0.0, "lat_dev_rms_m": 0.0, "progress": 0.0, "min_ttc_s": None,
          "notes": f"exception: {exc}",
        }
      row["stack"] = stack_name
      results[stack_name].append(row)
      print(f"[{stack_name}] {row['scenario']} {row['status']} coll={row['collisions']} dep={row['lane_departures']} dmax={row['lat_dev_max_m']}")

  report = {
    "inventory": inv,
    "runtime_s": round(time.time() - t0, 2),
    "n_specs": len(specs),
    "heliora": _aggregate(results["heliora"]),
    "stock": _aggregate(results["stock"]),
    "heliora_by_source": _by_source(results["heliora"]),
    "stock_by_source": _by_source(results["stock"]),
    "results": results,
  }
  (out_dir / "realworld_report.json").write_text(json.dumps(report, indent=2))
  print(json.dumps({
    "heliora": report["heliora"],
    "stock": report["stock"],
    "heliora_by_source": report["heliora_by_source"],
    "stock_by_source": report["stock_by_source"],
    "runtime_s": report["runtime_s"],
  }, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
