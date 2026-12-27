#!/usr/bin/env python3
"""Resumable, parallel batch runner for Heliora full-coverage simulation (1,000+ scenarios)."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT_SUITE = SUITE_DIR.parent.parent
_target = os.environ.get("HELIORA_TARGET_REPO")
if _target:
  for _p in (os.path.join(_target, "opendbc_repo"), _target):
    if _p in sys.path:
      sys.path.remove(_p)
    sys.path.insert(0, _p)
  import openpilot  # noqa: F401  # bind target-branch controls before simulator path
  import opendbc  # noqa: F401
_sim_root = os.environ.get("HELIORA_SIM_ROOT", str(REPO_ROOT_SUITE))
if _sim_root in sys.path:
  sys.path.remove(_sim_root)
sys.path.insert(0, _sim_root)

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.generator import FullScenarioSpec, generate_scenarios
from tools.heliora_sim.gpu_harness.backend import detect_gpu_capabilities, run_full_scenario
from tools.heliora_sim.openscenario import load_xosc_directory
from tools.heliora_sim.report_html import (
  render_batch_html,
  render_batch_markdown,
  render_comparison_markdown,
)
from tools.heliora_sim.scenarios import build_scenarios, run_route_replay_check, run_scenario

_WORKER_STACK = None


_WORKER_PERCEPTION = "realistic"


def _init_controls_worker() -> None:
  global _WORKER_STACK
  _WORKER_STACK = load_branch_stack()
  _WORKER_STACK.perception_mode = _WORKER_PERCEPTION


def _run_controls_worker(spec_dict: dict[str, Any]) -> dict[str, Any]:
  spec = FullScenarioSpec.from_dict(spec_dict)
  return run_full_scenario(spec, stack=_WORKER_STACK, backend="controls")


def _git_info(repo_dir: str) -> dict[str, str]:
  def _cmd(args: list[str]) -> str:
    try:
      return subprocess.check_output(["git", "-C", repo_dir, *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
      return "unknown"
  return {
    "commit": _cmd(["rev-parse", "--short", "HEAD"]),
    "commit_full": _cmd(["rev-parse", "HEAD"]),
    "subject": _cmd(["log", "-1", "--pretty=%s"]),
  }


def _aggregate_by_category(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
  groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
  for r in results:
    groups[r.get("category", "core_suite")].append(r)

  out: dict[str, dict[str, Any]] = {}
  for cat, rows in sorted(groups.items()):
    passed = sum(1 for r in rows if r["status"] == "PASS")
    warned = sum(1 for r in rows if r["status"] == "WARN")
    failed = sum(1 for r in rows if r["status"] == "FAIL")
    collisions = sum(1 for r in rows if (r.get("min_gap_m") is not None and r["min_gap_m"] < 0.0))
    lane_deps = sum(int(r.get("lane_departures", 0)) for r in rows)
    mean_rms = float(np.mean([r["lat_dev_rms_m"] for r in rows])) if rows else 0.0
    worst_max = float(np.max([r["lat_dev_max_m"] for r in rows])) if rows else 0.0
    out[cat] = {
      "total": len(rows),
      "passed": passed,
      "warned": warned,
      "failed": failed,
      "collisions": collisions,
      "lane_departures": lane_deps,
      "mean_lat_rms_m": round(mean_rms, 4),
      "worst_lat_max_m": round(worst_max, 4),
    }
  return out


def _load_checkpoint(ckpt_path: Path) -> dict[str, dict[str, Any]]:
  done: dict[str, dict[str, Any]] = {}
  if not ckpt_path.exists():
    return done
  with open(ckpt_path) as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      try:
        row = json.loads(line)
        done[row["scenario"]] = row
      except Exception:
        pass
  return done


def _append_checkpoint(ckpt_path: Path, row: dict[str, Any]) -> None:
  with open(ckpt_path, "a") as f:
    f.write(json.dumps(row) + "\n")


def main() -> int:
  parser = argparse.ArgumentParser(description="Heliora resumable full-scenario batch simulator")
  parser.add_argument("--branch", default="master", help="Branch label for report")
  parser.add_argument("--target-repo", default=str(REPO_ROOT_SUITE), help="Checked-out target branch repo path")
  parser.add_argument("--out-dir", default=str(REPO_ROOT_SUITE / "sim_reports_full"), help="Output directory")
  parser.add_argument("--count", type=int, default=1000, help="Number of procedural scenarios to generate")
  parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
  parser.add_argument("--categories", nargs="*", default=None, help="Optional subset of categories")
  parser.add_argument("--xosc-dir", default=str(SUITE_DIR / "xosc_samples"), help="Directory of OpenSCENARIO (.xosc) files")
  parser.add_argument("--no-core", action="store_true", help="Skip the 17 core sim_suite scenarios")
  parser.add_argument("--backend", choices=["auto", "controls", "metadrive", "carla"], default="auto")
  parser.add_argument("--multicam", action="store_true", help="Enable Tesla HW4 side/rear cameras on GPU backends")
  parser.add_argument("--high-quality", action="store_true", help="Enable high-quality rendering in MetaDrive")
  parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes for CPU controls backend")
  parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoint JSONL")
  parser.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "CAND_JSON"), help="Compare two report JSONs and exit")
  parser.add_argument("--compare-out", default=None, help="Output path for comparison Markdown")
  parser.add_argument("--perception", choices=["perfect", "realistic"], default="realistic",
                      help="Lead/pedestrian perception model (default: realistic)")
  args = parser.parse_args()

  if args.compare:
    base = json.loads(Path(args.compare[0]).read_text())
    cand = json.loads(Path(args.compare[1]).read_text())
    md = render_comparison_markdown(base, cand)
    if args.compare_out:
      out_md = Path(args.compare_out)
      out_md.parent.mkdir(parents=True, exist_ok=True)
      out_md.write_text(md)
      print(f"Wrote comparison report: {out_md}")
    else:
      print(md)
    return 0

  t0 = time.perf_counter()
  caps = detect_gpu_capabilities()
  chosen_backend = caps["recommended_backend"] if args.backend == "auto" else args.backend

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  slug = args.branch.replace("/", "__")
  ckpt_path = out_dir / f"{slug}_checkpoint.jsonl"

  if not args.resume and ckpt_path.exists():
    ckpt_path.unlink()

  completed = _load_checkpoint(ckpt_path) if args.resume else {}
  stack = load_branch_stack()
  stack.perception_mode = args.perception
  global _WORKER_PERCEPTION
  _WORKER_PERCEPTION = args.perception

  ordered_ids: list[str] = []
  if not args.no_core:
    core_specs = build_scenarios()
    for cs in core_specs:
      ordered_ids.append(cs.name)
      if cs.name not in completed:
        res = run_scenario(cs, stack)
        res["category"] = "core_suite"
        res["backend"] = "controls_100hz"
        completed[cs.name] = res
        _append_checkpoint(ckpt_path, res)
    ordered_ids.append("route_replay_60s")
    if "route_replay_60s" not in completed:
      rr = run_route_replay_check(stack)
      rr["category"] = "core_suite"
      rr["backend"] = "controls_100hz"
      completed["route_replay_60s"] = rr
      _append_checkpoint(ckpt_path, rr)

  full_specs: list[FullScenarioSpec] = []
  if args.count > 0:
    full_specs.extend(generate_scenarios(count=args.count, seed=args.seed, categories=args.categories))
  if args.xosc_dir:
    full_specs.extend(load_xosc_directory(args.xosc_dir))

  pending_specs: list[FullScenarioSpec] = []
  for sp in full_specs:
    ordered_ids.append(sp.scenario_id)
    if sp.scenario_id not in completed:
      pending_specs.append(sp)

  print(
    f"[heliora-simfull] branch={args.branch} backend={chosen_backend} "
    f"total={len(ordered_ids)} cached={len(ordered_ids) - len(pending_specs)} pending={len(pending_specs)}"
  )

  if pending_specs:
    if chosen_backend == "controls" and args.workers > 1 and len(pending_specs) > 4:
      n_workers = max(1, min(args.workers, os.cpu_count() or 2))
      with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_controls_worker) as pool:
        for i, res in enumerate(pool.map(_run_controls_worker, [s.to_dict() for s in pending_specs], chunksize=8), 1):
          completed[res["scenario"]] = res
          _append_checkpoint(ckpt_path, res)
          if i % 200 == 0 or i == len(pending_specs):
            print(f"  progress: {i}/{len(pending_specs)} ({time.perf_counter() - t0:.1f}s)")
    else:
      for i, sp in enumerate(pending_specs, 1):
        try:
          res = run_full_scenario(
            sp,
            stack=stack,
            backend=chosen_backend,
            multicam=args.multicam,
            target_repo=args.target_repo,
            high_quality=args.high_quality,
          )
        except Exception as exc:
          res = {
            "scenario": sp.scenario_id,
            "category": sp.category,
            "description": sp.description,
            "backend": chosen_backend,
            "multicam": args.multicam,
            "duration_s": sp.duration_s,
            "v_cruise_kph": sp.v_cruise_kph,
            "speed_min_kph": 0.0,
            "speed_max_kph": 0.0,
            "lat_dev_rms_m": 0.0,
            "lat_dev_max_m": 0.0,
            "lane_departures": 0,
            "lat_jerk_rms_mps3": 0.0,
            "lat_jerk_max_mps3": 0.0,
            "long_jerk_rms_mps3": 0.0,
            "disengagements": 0,
            "min_gap_m": None,
            "steady_gap_m": None,
            "max_lateral_buffer_m": 0.0,
            "can_frames_sent": 0,
            "status": "FAIL",
            "notes": f"harness_error: {type(exc).__name__}: {exc}",
          }
        completed[res["scenario"]] = res
        _append_checkpoint(ckpt_path, res)
        rt = res.get("realtime_factor")
        extra = f" rt={rt}" if rt is not None else ""
        print(
          f"  [{i}/{len(pending_specs)}] {sp.scenario_id} {res['status']} "
          f"lat_rms={res.get('lat_dev_rms_m')}{extra} ({time.perf_counter() - t0:.1f}s)",
          flush=True,
        )

  results = [completed[sid] for sid in ordered_ids if sid in completed]
  runtime_s = time.perf_counter() - t0
  passed = sum(1 for r in results if r["status"] == "PASS")
  warned = sum(1 for r in results if r["status"] == "WARN")
  failed = sum(1 for r in results if r["status"] == "FAIL")

  fidelity = (
    "GPU vision-in-the-loop (MetaDrive + real openpilot modeld)"
    if chosen_backend == "metadrive"
    else (
      "GPU vision-in-the-loop (CARLA + real openpilot modeld)"
      if chosen_backend == "carla"
      else "controls-level closed-loop (100 Hz Tesla Model Y plant, real openpilot/opendbc controls, UAE perception noise model)"
    )
  )

  report = {
    "meta": {
      "branch": args.branch,
      "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
      "git": _git_info(args.target_repo),
      "host": platform.platform(),
      "backend": chosen_backend,
      "multicam": args.multicam,
      "gpu_capabilities": caps,
      "fidelity": fidelity,
      "juniper_fw_recognized": stack.juniper_fw_recognized,
      "detected_features": stack.detected_features,
      "camera_offset_supported": stack.camera_offset_supported,
      "lateral_buffer_active": stack.lateral_buffer_obj is not None,
      "perception": args.perception,
      "seed": args.seed,
      "runtime_s": round(runtime_s, 3),
    },
    "summary": {
      "total": len(results),
      "passed": passed,
      "warned": warned,
      "failed": failed,
    },
    "by_category": _aggregate_by_category(results),
    "results": results,
  }

  json_path = out_dir / f"{slug}_report.json"
  md_path = out_dir / f"{slug}_report.md"
  html_path = out_dir / f"{slug}_report.html"

  json_path.write_text(json.dumps(report, indent=2))
  md_path.write_text(render_batch_markdown(report))
  html_path.write_text(render_batch_html(report))

  print(f"Summary [{args.branch}]: {passed} PASS, {warned} WARN, {failed} FAIL / {len(results)} ({runtime_s:.2f}s)")
  print(f"Reports: {json_path} | {md_path} | {html_path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
