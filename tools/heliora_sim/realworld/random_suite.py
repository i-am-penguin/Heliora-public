#!/usr/bin/env python3
"""Randomized closed-loop variants. Not the sealed holdout."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.realworld.closed_loop import RealRunSpec, apply_stock_baseline, run_real_scene
from tools.heliora_sim.realworld.scene import AgentTrack, RealScene

LANE_HALF_MARGIN_M = (3.65 - 1.978) / 2.0


def _scene(name: str, speed: float, duration: float, agents: list[AgentTrack], curve: float = 0.0) -> RealScene:
  length = speed * duration + 160.0
  xs = np.linspace(0.0, length, 24)
  ys = curve * np.sin(xs / 80.0)
  return RealScene(
    name, "random_suite", duration,
    np.stack([xs, ys], axis=1),
    ego_t=np.array([0.0, duration]),
    ego_xy=np.array([[0.0, 0.0], [float(xs[-1]), float(ys[-1])]]),
    ego_yaw=np.array([0.0, 0.0]),
    ego_v=np.array([speed, speed]),
    agents=agents,
  )


def _car(aid: str, t1: float, x0: float, x1: float, y0: float, y1: float, v: float) -> AgentTrack:
  return AgentTrack(aid, np.array([0.0, t1]), np.array([x0, x1]), np.array([y0, y1]),
                    np.array([0.0, 0.0]), np.array([v, v]))


def build(seed: int = 17, n_each: int = 2) -> list[tuple[str, RealRunSpec]]:
  rng = np.random.default_rng(seed)
  out = []
  kinds = ["cut_in", "merge", "roundabout", "urban_stop", "curve", "laneless", "adjacent",
           "stalled_curve", "debris_crest", "close_range", "adversarial"]
  for kind in kinds:
    for i in range(n_each):
      speed = float(rng.uniform(8.0, 33.0))
      duration = 10.0
      agents = []
      weather = str(rng.choice(["clear", "night", "rain"]))
      line_prob = 0.9
      curve = 0.0
      if kind == "cut_in":
        agents.append(_car("lead", duration, 40.0, 40.0 + speed * duration, 3.4, 0.1, speed - 1.0))
      elif kind == "merge":
        agents.append(_car("merge", duration, 28.0, 28.0 + (speed - 2.0) * duration, -3.5, -0.2, speed - 2.0))
      elif kind == "roundabout":
        speed = float(rng.uniform(6.0, 12.0))
        curve = 8.0
        agents.append(_car("circ", duration, 22.0, 8.0, 4.0, 0.4, 6.0))
      elif kind == "urban_stop":
        speed = float(rng.uniform(8.0, 14.0))
        agents.append(_car("lead", duration, 24.0, 24.0, 0.0, 0.0, 0.0))
      elif kind == "curve":
        curve = float(rng.uniform(4.0, 10.0))
        agents.append(_car("lead", duration, 45.0, 45.0 + (speed - 2.0) * duration, 0.0, 0.0, speed - 2.0))
      elif kind == "laneless":
        line_prob = 0.15
        agents.append(_car("lead", duration, 36.0, 36.0 + speed * duration, 0.1, 0.1, speed))
      elif kind == "stalled_curve":
        speed = float(rng.uniform(18.0, 28.0))
        curve = float(rng.uniform(6.0, 12.0))
        stalled = _car("stalled", duration, float(rng.uniform(48.0, 70.0)), float(rng.uniform(48.0, 70.0)), 0.0, 0.0, 0.0)
        stalled.reveal_s = float(rng.uniform(18.0, 32.0))
        agents.append(stalled)
      elif kind == "debris_crest":
        speed = float(rng.uniform(16.0, 26.0))
        debris = _car("debris", duration, float(rng.uniform(42.0, 62.0)), float(rng.uniform(42.0, 62.0)), 0.2, 0.2, 0.0)
        debris.kind = "debris"
        debris.width_m = 0.6
        debris.length_m = 0.7
        debris.reveal_s = float(rng.uniform(16.0, 28.0))
        agents.append(debris)
      elif kind == "close_range":
        agents.append(_car("lead", duration, float(rng.uniform(16.0, 24.0)), 8.0, 0.0, 0.0, max(2.0, speed - 6.0)))
      elif kind == "adversarial":
        cutter = _car("adv", duration, 32.0, 18.0, 3.2, 0.2, speed - 3.0)
        agents.append(cutter)
      elif kind == "adjacent":
        agents.append(_car("left", duration, 6.0, 6.0 + speed * duration, 3.3, 3.3, speed))
        agents.append(_car("lead", duration, 40.0, 40.0 + speed * duration, 0.0, 0.0, speed))
      scene = _scene(f"{kind}_{i}", speed, duration, agents, curve=curve)
      spec = RealRunSpec(
        scene, scene.scene_id, duration_s=duration, reactive=False, weather=weather,
        line_prob=line_prob, v_cruise_kph=speed * 3.6, use_video=False,
        perception_noise_m=0.08 if weather != "clear" else 0.0,
      )
      out.append((kind, spec))
  return out


def run(stack_name: str) -> dict:
  stack = load_branch_stack()
  if stack_name == "stock":
    apply_stock_baseline(stack)
  rows = []
  for kind, spec in build():
    row = run_real_scene(spec, stack)
    buf = float(row.get("max_lateral_buffer_m") or 0.0)
    rows.append({
      "kind": kind,
      "scenario": spec.name,
      "status": row["status"],
      "collisions": row["collisions"],
      "lane_departures": row["lane_departures"],
      "harsh_brakes": row["harsh_brakes"],
      "buffer_m": buf,
      "buffer_crosses_line": buf > LANE_HALF_MARGIN_M,
      "lat_dev_max_m": row["lat_dev_max_m"],
    })
  return {
    "stack": stack_name,
    "n": len(rows),
    "pass": sum(1 for r in rows if r["status"] == "PASS"),
    "collisions": sum(int(r["collisions"]) for r in rows),
    "lane_departures": sum(int(r["lane_departures"]) for r in rows),
    "harsh": sum(int(r["harsh_brakes"]) for r in rows),
    "buffer_crosses_line": sum(1 for r in rows if r["buffer_crosses_line"]),
    "max_buffer_m": max(float(r["buffer_m"]) for r in rows),
    "rows": rows,
  }


def main() -> int:
  heliora = run("heliora")
  stock = run("stock")
  Path("/tmp/random_suite.json").write_text(json.dumps({"heliora": heliora, "stock": stock}, indent=2))
  for item in (heliora, stock):
    print(json.dumps({k: item[k] for k in item if k != "rows"}))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
