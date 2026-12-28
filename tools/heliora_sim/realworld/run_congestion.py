#!/usr/bin/env python3
"""Harness-matched sudden-congestion validation. Not the sealed holdout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.realworld.closed_loop import RealRunSpec, apply_stock_baseline, run_real_scene
from tools.heliora_sim.realworld.scene import AgentTrack, RealScene


def _scene(data: dict) -> RealScene:
  agents = []
  for a in data.get("agents", []):
    track = AgentTrack(
      agent_id=str(a.get("id", a.get("agent_id", "a"))),
      t=np.asarray(a["t"], dtype=np.float64),
      x=np.asarray(a["x"], dtype=np.float64),
      y=np.asarray(a["y"], dtype=np.float64),
      yaw=np.asarray(a["yaw"], dtype=np.float64),
      v=np.asarray(a["v"], dtype=np.float64),
      length_m=float(a.get("length_m", 4.6)),
      width_m=float(a.get("width_m", 1.9)),
      kind=str(a.get("kind", "car")),
    )
    if a.get("reveal_s") is not None:
      track.reveal_s = float(a["reveal_s"])
    agents.append(track)
  xy = np.asarray(data["centerline"], dtype=np.float64)
  ego_xy = np.asarray(data["ego_xy"], dtype=np.float64)
  return RealScene(
    scene_id=str(data["scene_id"]),
    source=str(data.get("source", "congestion")),
    duration_s=float(data["duration_s"]),
    centerline_xy=xy,
    ego_t=np.asarray(data["ego_t"], dtype=np.float64),
    ego_xy=ego_xy,
    ego_yaw=np.asarray(data["ego_yaw"], dtype=np.float64),
    ego_v=np.asarray(data["ego_v"], dtype=np.float64),
    agents=agents,
    tags=list(data.get("tags") or []),
  )


def _run_split(spec_dir: Path, stack_name: str) -> dict:
  stack = load_branch_stack()
  if stack_name == "stock":
    apply_stock_baseline(stack)
  rows = []
  for path in sorted(spec_dir.glob("*.json")):
    data = json.loads(path.read_text())
    scene = _scene(data)
    spec = RealRunSpec(
      scene, data["name"], duration_s=float(data["duration_s"]),
      reactive=bool(data.get("reactive", False)),
      weather=str(data.get("weather", "clear")),
      line_prob=float(data.get("line_prob", 0.9)),
      v_cruise_kph=float(data["v_cruise_kph"]),
      perception_noise_m=float(data.get("perception_noise_m", 0.0)),
      use_video=False,
      evasive_lane_change=bool(data.get("evasive_lane_change", False)),
      wet=bool(data.get("wet", False)),
      shoulder_available=bool(data.get("shoulder_available", False)),
    )
    row = run_real_scene(spec, stack)
    row["escape"] = abs(float(getattr(stack, "_escape_d", 0.0))) > 0.2
    rows.append(row)
  n = len(rows)
  passed = sum(1 for r in rows if r.get("status") == "PASS")
  return {
    "stack": stack_name,
    "n": n,
    "pass": passed,
    "collisions": int(sum(int(r.get("collisions", 0)) for r in rows)),
    "lane_departures": int(sum(int(r.get("lane_departures", 0)) for r in rows)),
    "escapes": int(sum(1 for r in rows if r.get("escape"))),
    "progress_mean": round(float(sum(float(r.get("progress", 0.0)) for r in rows) / n), 4) if n else 0.0,
    "rows": [{k: r.get(k) for k in ("scenario", "status", "collisions", "lane_departures", "progress", "escape", "reasons")} for r in rows],
  }


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--specs", required=True)
  p.add_argument("--stack", choices=["heliora", "stock"], default="heliora")
  p.add_argument("--out", default="")
  args = p.parse_args()
  summary = _run_split(Path(args.specs), args.stack)
  text = json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2)
  print(text)
  if args.out:
    Path(args.out).write_text(json.dumps(summary, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
