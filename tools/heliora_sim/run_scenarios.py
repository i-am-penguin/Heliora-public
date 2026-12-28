#!/usr/bin/env python3
"""Stable closed-loop entry point for an external scenario directory.

The gate can call:
  python tools/heliora_sim/run_scenarios.py --specs <dir> --out <tmp>

Each JSON file in --specs is one scenario. Results are written to --out.
This runner never reads sim/holdout.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.physics import CameraMount
from tools.heliora_sim.realworld.closed_loop import RealRunSpec, apply_stock_baseline, run_real_scene
from tools.heliora_sim.realworld.scene import AgentTrack, RealScene

_WORKER_STACKS: dict = {}


def _arr(value, width: int | None = None):
  out = np.asarray(value, dtype=np.float64)
  if width is not None and out.ndim == 1:
    out = out.reshape(-1, width)
  return out


def scene_from_spec(item: dict) -> RealScene:
  agents = []
  for ag in item.get("agents", []):
    agents.append(AgentTrack(
      agent_id=str(ag.get("id", ag.get("agent_id", "agent"))),
      t=_arr(ag["t"]),
      x=_arr(ag["x"]),
      y=_arr(ag["y"]),
      yaw=_arr(ag.get("yaw", [0.0] * len(ag["t"]))),
      v=_arr(ag.get("v", [0.0] * len(ag["t"]))),
      length_m=float(ag.get("length_m", 4.6)),
      width_m=float(ag.get("width_m", 1.9)),
      kind=str(ag.get("kind", "car")),
    ))
    agents[-1].reactive_override = bool(ag["reactive"]) if "reactive" in ag else None
    agents[-1].yield_delay_s = float(ag.get("yield_delay_s", 0.0))
    agents[-1].yield_decel = float(ag.get("yield_decel", 4.0))
    if "reveal_s" in ag:
      agents[-1].reveal_s = float(ag["reveal_s"])
  ego_t = _arr(item.get("ego_t", [0.0, float(item.get("duration_s", 8.0))]))
  ego_xy = _arr(item.get("ego_xy", item.get("centerline")), 2)
  return RealScene(
    scene_id=str(item.get("scene_id", item.get("name", "scene"))),
    source=str(item.get("source", "external")),
    duration_s=float(item.get("duration_s", 8.0)),
    centerline_xy=_arr(item.get("centerline", ego_xy), 2),
    lane_width_m=float(item.get("lane_width_m", 3.65)),
    ego_t=ego_t,
    ego_xy=ego_xy,
    ego_yaw=_arr(item.get("ego_yaw", [0.0] * len(ego_t))),
    ego_v=_arr(item.get("ego_v", [15.0] * len(ego_t))),
    agents=agents,
    tags=list(item.get("tags", [])),
  )


def spec_from_item(item: dict) -> RealRunSpec:
  scene = scene_from_spec(item)
  mount = None
  if item.get("mount"):
    m = item["mount"]
    mount = CameraMount(
      pitch_deg=float(m.get("pitch_deg", 0.0)),
      yaw_deg=float(m.get("yaw_deg", 0.0)),
      lateral_offset_m=float(m.get("lateral_offset_m", 0.0)),
    )
  return RealRunSpec(
    scene=scene,
    name=str(item.get("name", scene.scene_id)),
    duration_s=float(item.get("duration_s", 8.0)),
    reactive=bool(item.get("reactive", True)),
    weather=str(item.get("weather", "clear")),
    line_prob=float(item.get("line_prob", 0.95)),
    cut_in=bool(item.get("cut_in", False)),
    speed_bump=bool(item.get("speed_bump", False)),
    mount=mount,
    v_cruise_kph=item.get("v_cruise_kph"),
    perception_noise_m=float(item.get("perception_noise_m", 0.0)),
    use_video=False,
    evasive_lane_change=bool(item.get("evasive_lane_change", False)),
    wet=bool(item.get("wet", False)),
    shoulder_available=bool(item.get("shoulder_available", False)),
    require_right_signal=bool(item.get("require_right_signal", False)),
    exit_s=item.get("exit_s"),
    yield_stop=bool(item.get("yield_stop", False)),
  )


def load_specs(specs_dir: Path) -> list[RealRunSpec]:
  paths = sorted(specs_dir.glob("*.json"))
  if not paths and (specs_dir / "specs.json").exists():
    paths = [specs_dir / "specs.json"]
  items: list[dict] = []
  for path in paths:
    data = json.loads(path.read_text())
    if isinstance(data, list):
      items.extend(data)
    elif isinstance(data, dict) and "scenarios" in data:
      items.extend(data["scenarios"])
    elif isinstance(data, dict):
      items.append(data)
  return [spec_from_item(item) for item in items]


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
      "status": "FAIL", "progress": 0.0, "notes": f"exception: {exc}",
    }
  row["stack"] = stack_name
  return row


def _aggregate(rows: list[dict]) -> dict:
  n = len(rows)
  if n == 0:
    return {"n": 0, "passed": 0, "failed": 0}
  return {
    "n": n,
    "passed": sum(1 for r in rows if r.get("status") == "PASS"),
    "failed": sum(1 for r in rows if r.get("status") != "PASS"),
    "collisions": int(sum(r.get("collisions", 0) for r in rows)),
    "lane_departures": int(sum(r.get("lane_departures", 0) for r in rows)),
    "off_road": int(sum(r.get("off_road", 0) for r in rows)),
    "harsh_brakes": int(sum(r.get("harsh_brakes", 0) for r in rows)),
    "progress_mean": round(sum(float(r.get("progress", 0.0)) for r in rows) / n, 3),
  }


def run_specs(specs_dir: Path, out_dir: Path, stack: str = "both", workers: int | None = None) -> dict:
  specs = load_specs(specs_dir)
  stacks = ["heliora", "stock"] if stack == "both" else [stack]
  jobs = [(name, spec) for name in stacks for spec in specs]
  n_workers = max(1, min(workers or (os.cpu_count() or 1), len(jobs) or 1))
  t0 = time.time()
  if n_workers == 1:
    rows = [_run_job(job) for job in jobs]
  else:
    with Pool(processes=n_workers, initializer=_init_worker) as pool:
      rows = pool.map(_run_job, jobs, chunksize=1)
  grouped = {name: [r for r in rows if r["stack"] == name] for name in stacks}
  report = {
    "n_specs": len(specs),
    "workers": n_workers,
    "runtime_s": round(time.time() - t0, 2),
    "stacks": {name: _aggregate(grouped[name]) for name in stacks},
    "results": grouped,
  }
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "scenario_report.json").write_text(json.dumps(report, indent=2))
  return report


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--specs", required=True, help="Directory of scenario JSON files")
  p.add_argument("--out", required=True, help="Output directory")
  p.add_argument("--stack", choices=["heliora", "stock", "both"], default="both")
  p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
  args = p.parse_args()
  report = run_specs(Path(args.specs), Path(args.out), stack=args.stack, workers=args.workers)
  print(json.dumps({
    "n_specs": report["n_specs"],
    "workers": report["workers"],
    "runtime_s": report["runtime_s"],
    "stacks": report["stacks"],
  }, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
