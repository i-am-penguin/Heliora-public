#!/usr/bin/env python3
"""Batch closed-loop evaluation of real driving logs: Heliora vs stock openpilot."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from collections import Counter
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.realworld.catalog import discover_all, inventory, split_scenes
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
    "collisions": int(sum(r.get("collisions", 0) for r in rows)),
    "lane_departures": int(sum(r.get("lane_departures", 0) for r in rows)),
    "off_road": int(sum(r.get("off_road", 0) for r in rows)),
    "harsh_brakes": int(sum(r.get("harsh_brakes", 0) for r in rows)),
    "disengagements": int(sum(r.get("disengagements", 0) for r in rows)),
    "pass": int(sum(1 for r in rows if r["status"] == "PASS")),
    "warn": int(sum(1 for r in rows if r["status"] == "WARN")),
    "fail": int(sum(1 for r in rows if r["status"] == "FAIL")),
    "lat_dev_max_mean_m": round(sum(r.get("lat_dev_max_m", 0.0) for r in rows) / n, 4),
    "lat_dev_rms_mean_m": round(sum(r.get("lat_dev_rms_m", 0.0) for r in rows) / n, 4),
    "progress_mean": round(sum(r.get("progress", 0.0) for r in rows) / n, 3),
    "max_lateral_buffer_mean_m": round(sum(r.get("max_lateral_buffer_m", 0.0) for r in rows) / n, 3),
    "min_adjacent_lat_gap_m": min((r["min_adjacent_lat_gap_m"] for r in rows if r.get("min_adjacent_lat_gap_m") is not None), default=None),
    "min_accel_mps2": min((r.get("min_accel_mps2", 0.0) for r in rows), default=None),
    "min_ttc_s": min((r["min_ttc_s"] for r in rows if r.get("min_ttc_s") is not None), default=None),
    "peak_jerk_mps3": round(max((r.get("peak_jerk_mps3", 0.0) for r in rows), default=0.0), 3),
    "rms_jerk_mean_mps3": round(sum(r.get("rms_jerk_mps3", 0.0) for r in rows) / n, 3),
    "peak_decel_non_emergency_mps2": round(min((r.get("peak_decel_non_emergency_mps2", 0.0) for r in rows), default=0.0), 3),
    "brake_onset_jerk_mps3": round(max((r.get("brake_onset_jerk_mps3", 0.0) for r in rows), default=0.0), 3),
    "brake_oscillations": int(sum(r.get("brake_oscillations", 0) for r in rows)),
  }


def _write_markdown(report: dict, path: Path) -> None:
  lines = [
    "# Heliora real-world closed-loop scorecard",
    "",
    f"- Runtime: {report.get('runtime_s')} s",
    f"- Specs: {report.get('n_specs')}",
    f"- Workers: {report.get('workers')}",
    "",
    "Comfort thresholds follow ISO 15622:2018 ACC limits: average automatic deceleration <= 3.5 m/s^2 over 2 s and average negative jerk <= 2.5 m/s^3 over 1 s above 20 m/s. Naturalistic comfortable braking is typically within about 2-3 m/s^2. Outside true emergencies Heliora ramps brake commands at <= 2.0 m/s^3 and caps non-emergency decel at 2.5 m/s^2.",
    "",
    "## Aggregate",
    "",
    "| Stack | N | Collisions | Off-road | Lane dep. | Harsh brakes | Lat dev max mean (m) | Lat buffer mean (m) | Progress |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
  ]
  for name in ("heliora", "stock"):
    a = report.get(name) or {}
    lines.append(
      f"| {name} | {a.get('n', 0)} | {a.get('collisions', 0)} | {a.get('off_road', 0)} | "
      f"{a.get('lane_departures', 0)} | {a.get('harsh_brakes', 0)} | {a.get('lat_dev_max_mean_m', '')} | "
      f"{a.get('max_lateral_buffer_mean_m', '')} | {a.get('progress_mean', '')} |"
    )
  lines += [
    "",
    "## Comfort",
    "",
    "| Stack | Peak jerk | RMS jerk mean | Peak non-emergency decel | Brake onset jerk | Brake oscillations |",
    "|---|---:|---:|---:|---:|---:|",
  ]
  for name in ("heliora", "stock"):
    a = report.get(name) or {}
    lines.append(
      f"| {name} | {a.get('peak_jerk_mps3', '')} | {a.get('rms_jerk_mean_mps3', '')} | "
      f"{a.get('peak_decel_non_emergency_mps2', '')} | {a.get('brake_onset_jerk_mps3', '')} | "
      f"{a.get('brake_oscillations', '')} |"
    )
  lines += ["", "## Per dataset", ""]
  sources = sorted(set(report.get("heliora_by_source", {})) | set(report.get("stock_by_source", {})))
  lines.append("| Dataset | Heliora N | H coll | H off-road | H lat max | H progress | Stock N | S coll | S off-road | S lat max | S progress |")
  lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
  for src in sources:
    h = report.get("heliora_by_source", {}).get(src, {})
    s = report.get("stock_by_source", {}).get(src, {})
    lines.append(
      f"| {src} | {h.get('n', 0)} | {h.get('collisions', 0)} | {h.get('off_road', 0)} | "
      f"{h.get('lat_dev_max_mean_m', '')} | {h.get('progress_mean', '')} | "
      f"{s.get('n', 0)} | {s.get('collisions', 0)} | {s.get('off_road', 0)} | "
      f"{s.get('lat_dev_max_mean_m', '')} | {s.get('progress_mean', '')} |"
    )
  path.write_text("\n".join(lines) + "\n")


_WORKER_STACKS: dict = {}


def _init_worker() -> None:
  _WORKER_STACKS.clear()


def _stack_for(stack_name: str):
  if stack_name not in _WORKER_STACKS:
    stack = load_branch_stack()
    if stack_name == "stock":
      apply_stock_baseline(stack)
    _WORKER_STACKS[stack_name] = stack
  return _WORKER_STACKS[stack_name]


def _run_job(job) -> dict:
  stack_name, spec = job
  try:
    row = run_real_scene(spec, _stack_for(stack_name))
  except Exception as exc:
    row = {
      "scenario": spec.name, "source": spec.scene.source, "scene_id": spec.scene.scene_id,
      "collisions": 0, "lane_departures": 0, "off_road": 0, "harsh_brakes": 0,
      "disengagements": 1, "status": "FAIL",
      "lat_dev_max_m": 0.0, "lat_dev_rms_m": 0.0, "progress": 0.0, "min_ttc_s": None,
      "max_lateral_buffer_m": 0.0, "min_adjacent_lat_gap_m": None, "min_accel_mps2": 0.0,
      "notes": f"exception: {exc}",
    }
  row["stack"] = stack_name
  return row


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
  p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
  p.add_argument("--split", choices=["all", "dev", "validation"], default="dev",
                 help="dev is the tuning split; validation is held back from fixes")
  args = p.parse_args()

  root = Path(args.data_root)
  inv = inventory(root, parse_scenes=False)
  out_dir = Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "inventory.json").write_text(json.dumps(inv, indent=2))
  print(json.dumps({"files": inv["files"], "commavq": inv["commavq"]}, indent=2))
  if args.inventory_only:
    return 0

  print("[scorecard] discovering scenes", flush=True)
  scenes = split_scenes(discover_all(root, av2_limit=48, nuplan_db_limit=16), args.split)
  scenes = _stratified(scenes, args.per_source, args.limit)
  print(f"[scorecard] split={args.split} selected {len(scenes)} scenes", flush=True)
  specs: list[RealRunSpec] = []
  for i, sc in enumerate(scenes):
    specs.append(RealRunSpec(sc, f"{sc.scene_id}__base", duration_s=args.duration, reactive=True, use_video=False))
    if i < args.uae_subset:
      for v in build_uae_variants(sc):
        # A 130 km/h cruise is only meaningful on logs that are already highway-speed.
        if v.name.endswith("__highway130"):
          v_med = float(np.median(sc.ego_v)) if len(sc.ego_v) else 0.0
          if v_med < 22.0:
            continue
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

  jobs = [(stack_name, spec) for stack_name in stacks for spec in specs]
  workers = max(1, min(args.workers, len(jobs) or 1))
  if workers == 1:
    rows = [_run_job(job) for job in jobs]
  else:
    with Pool(processes=workers, initializer=_init_worker) as pool:
      rows = pool.map(_run_job, jobs, chunksize=1)
  for row in rows:
    results[row["stack"]].append(row)
    print(f"[{row['stack']}] {row['scenario']} {row['status']} coll={row['collisions']} dep={row['lane_departures']} dmax={row['lat_dev_max_m']}", flush=True)

  report = {
    "inventory": inv,
    "runtime_s": round(time.time() - t0, 2),
    "n_specs": len(specs),
    "workers": workers,
    "split": args.split,
    "heliora": _aggregate(results["heliora"]),
    "stock": _aggregate(results["stock"]),
    "heliora_by_source": _by_source(results["heliora"]),
    "stock_by_source": _by_source(results["stock"]),
    "results": results,
  }
  (out_dir / "realworld_report.json").write_text(json.dumps(report, indent=2))
  _write_markdown(report, out_dir / "realworld_report.md")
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
