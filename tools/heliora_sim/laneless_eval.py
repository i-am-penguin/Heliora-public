#!/usr/bin/env python3
"""Laneless / faded-line closed-loop evaluation using the real Heliora sim stack."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.scenarios import build_scenarios, run_scenario

PAIRS = {
  "nolines_straight": "straight_100",
  "nolines_curve": "gentle_curve_100",
  "faded_30": "straight_100",
  "faded_60": "straight_100",
  "faded_90": "straight_100",
  "lines_disappear_mid_curve": "gentle_curve_100",
  "sand_over_lines": "straight_100",
  "construction_shift": "clear_construction_shift",
  "unmarked_residential_parked": "clear_residential_parked",
  "desert_soft_edges": "straight_100",
  "night_unmarked": "straight_100",
  "roundabout_unmarked": "roundabout_curve",
  "merge_nolines": "clear_merge",
  "nolines_mount_tilt": "mount_tilt_in_range",
  "faded_mount_tilt": "mount_tilt_in_range",
  "nolines_adjacent_left": "adjacent_left_close",
}

LANELESS_NAMES = set(PAIRS) | {
  "straight_100", "gentle_curve_100", "straight_60", "straight_40", "roundabout_curve",
  "mount_tilt_in_range", "adjacent_left_close",
  "clear_construction_shift", "clear_residential_parked", "clear_merge",
}


def main() -> int:
  stack = load_branch_stack()
  specs = [s for s in build_scenarios() if s.name in LANELESS_NAMES]
  results = [run_scenario(spec, stack) for spec in specs]
  by_name = {r["scenario"]: r for r in results}

  rows = []
  failed = 0
  for name, pair in PAIRS.items():
    r = by_name[name]
    base = by_name[pair]
    base_rms = max(float(base["lat_dev_rms_m"]), 1e-4)
    ratio = float(r["lat_dev_rms_m"]) / base_rms
    within = ratio <= 1.20
    ok = (
      r["lane_departures"] == 0
      and r["disengagements"] == 0
      and r["status"] != "FAIL"
      and within
    )
    if name == "nolines_adjacent_left" and float(r.get("max_lateral_buffer_m") or 0.0) < 0.05:
      ok = False
    if not ok:
      failed += 1
    rows.append({
      **r,
      "pair": pair,
      "clear_lat_dev_rms_m": base["lat_dev_rms_m"],
      "rms_ratio_vs_clear": round(ratio, 3),
      "within_20pct": within,
      "laneless_status": "PASS" if ok else "FAIL",
    })

  out_dir = REPO_ROOT / "sim_reports"
  out_dir.mkdir(parents=True, exist_ok=True)
  report = {
    "summary": {"total": len(rows), "failed": failed, "passed": len(rows) - failed},
    "baselines": {n: by_name[n] for n in sorted(LANELESS_NAMES - set(PAIRS))},
    "results": rows,
  }
  (out_dir / "laneless_report.json").write_text(json.dumps(report, indent=2) + "\n")

  print("| Scenario | Clear pair | Lat RMS (m) | Clear RMS (m) | Ratio | Jerk RMS | Departures | Diseng. | Buffer (m) | Status |")
  print("|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|")
  for r in rows:
    print(
      f"| {r['scenario']} | {r['pair']} | {r['lat_dev_rms_m']:.3f} | {r['clear_lat_dev_rms_m']:.3f} | "
      f"{r['rms_ratio_vs_clear']:.2f} | {r['lat_jerk_rms_mps3']:.3f} | {r['lane_departures']} | "
      f"{r['disengagements']} | {r.get('max_lateral_buffer_m', 0):.2f} | {r['laneless_status']} |"
    )
  print(f"\n{report['summary']['passed']} PASS / {report['summary']['total']}  failed={failed}")
  return 0 if failed == 0 else 1


if __name__ == "__main__":
  raise SystemExit(main())
