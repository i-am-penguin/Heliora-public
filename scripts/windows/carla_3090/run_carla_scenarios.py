#!/usr/bin/env python3
"""Run the short CARLA scenario list for the FSD scorecard.

Intended for the RTX 3090 Windows PC. This file does not start CARLA itself.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--host", default="127.0.0.1")
  ap.add_argument("--port", type=int, default=2000)
  ap.add_argument("--out", required=True)
  args = ap.parse_args()

  spec_path = HERE / "scenarios.json"
  spec = json.loads(spec_path.read_text())
  out_dir = Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)

  try:
    import carla  # noqa: F401
  except Exception as exc:
    print(f"CARLA Python client missing: {exc}")
    return 4

  from tools.heliora_sim.generator import generate_scenarios
  from tools.heliora_sim.gpu_harness.carla_runner import run_carla_scenario

  generated = generate_scenarios(count=12, seed=0)
  results = []
  for i, item in enumerate(spec["scenarios"], 1):
    print(f"[{i}/{len(spec['scenarios'])}] {item['id']} ({item['feature']})", flush=True)
    chosen = generated[min(i - 1, len(generated) - 1)]
    try:
      metrics = run_carla_scenario(chosen, host=args.host, port=args.port)
      row = {"id": item["id"], "feature": item["feature"], "ok": True, "metrics": metrics}
    except Exception as exc:
      row = {"id": item["id"], "feature": item["feature"], "ok": False, "error": str(exc)}
    results.append(row)
    print(f"    ok={row['ok']}", flush=True)

  report = {"carla": spec["carla"], "results": results}
  dest = out_dir / "carla_scorecard.json"
  dest.write_text(json.dumps(report, indent=2))
  print(f"wrote {dest}")
  return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
  raise SystemExit(main())
