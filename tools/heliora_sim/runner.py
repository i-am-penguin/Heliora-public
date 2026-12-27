#!/usr/bin/env python3
"""Heliora simulation validation suite runner: produces JSON + Markdown reports for any branch."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT_SUITE = SUITE_DIR.parent.parent
if str(REPO_ROOT_SUITE) not in sys.path:
  sys.path.append(str(REPO_ROOT_SUITE))

from tools.heliora_sim.branch_hooks import load_branch_stack
from tools.heliora_sim.scenarios import build_scenarios, run_route_replay_check, run_scenario
from tools.heliora_sim.uae_scenarios import run_uae_perception_scenarios


def _git_info(repo_dir: str) -> dict:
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


def render_markdown(report: dict) -> str:
  lines: list[str] = []
  meta = report["meta"]
  s = report["summary"]
  bt = chr(96)
  lines.append(f"# Heliora Simulation Validation Report — {bt}{meta['branch']}{bt}")
  lines.append("")
  lines.append(f"- **Timestamp**: {meta['timestamp']}")
  lines.append(f"- **Commit**: {bt}{meta['git']['commit']}{bt} — {meta['git']['subject']}")
  lines.append(f"- **Fidelity**: {meta['fidelity']}")
  lines.append(f"- **2026 Model Y Juniper AWD EPS FW Recognized**: {bt}{meta['juniper_fw_recognized']}{bt}")
  feat_str = ", ".join(meta["detected_features"]) if meta["detected_features"] else "None (stock baseline)"
  lines.append(f"- **Detected Branch Features**: {feat_str}")
  lines.append(f"- **CameraOffset Support**: {bt}{meta['camera_offset_supported']}{bt} | **Lateral Buffer Hook**: {bt}{meta['lateral_buffer_active']}{bt}")
  lines.append(f"- **Summary**: **{s['passed']} PASS**, **{s['warned']} WARN**, **{s['failed']} FAIL** / {s['total']} scenarios (runtime: {meta['runtime_s']:.2f} s)")
  lines.append("")
  lines.append("## Scenario Results")
  lines.append("")
  lines.append("| Scenario | Speed (km/h) | Lat Dev RMS (m) | Lat Dev Max (m) | Lane Dep. | Lat Jerk RMS (m/s³) | Diseng. | Min Gap (m) | Status | Notes |")
  lines.append("|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|")
  for r in report["results"]:
    gap_str = f"{r['min_gap_m']:.2f}" if r["min_gap_m"] is not None else "—"
    lines.append(
      f"| {bt}{r['scenario']}{bt} | {r['v_cruise_kph']:.0f} | {r['lat_dev_rms_m']:.3f} | {r['lat_dev_max_m']:.3f} | "
      f"{r['lane_departures']} | {r['lat_jerk_rms_mps3']:.3f} | {r['disengagements']} | {gap_str} | **{r['status']}** | {r['notes']} |"
    )
  lines.append("")
  return "\n".join(lines)


def main() -> int:
  parser = argparse.ArgumentParser(description="Run Heliora headless simulation validation suite")
  parser.add_argument("--branch", default="master", help="Branch name label for report")
  parser.add_argument("--target-repo", default=str(REPO_ROOT_SUITE), help="Path to checked-out target branch repo")
  parser.add_argument("--out-dir", default=str(REPO_ROOT_SUITE / "sim_reports"), help="Output directory for JSON + MD reports")
  args = parser.parse_args()

  t0 = time.perf_counter()
  stack = load_branch_stack()
  scenarios = build_scenarios()

  results = [run_scenario(spec, stack) for spec in scenarios]
  results.append(run_route_replay_check(stack))
  results.extend(run_uae_perception_scenarios(stack))

  runtime_s = time.perf_counter() - t0
  passed = sum(1 for r in results if r["status"] == "PASS")
  warned = sum(1 for r in results if r["status"] == "WARN")
  failed = sum(1 for r in results if r["status"] == "FAIL")

  report = {
    "meta": {
      "branch": args.branch,
      "timestamp": datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds"),
      "git": _git_info(args.target_repo),
      "host": {
        "cpu_count": os.cpu_count(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "gpu": "none (headless CPU-only)",
      },
      "fidelity": (
        "100 Hz closed-loop Tesla Model Y bicycle/actuator plant + 20 Hz synthetic perception/mount/BSM frontend "
        "driving real openpilot controls (LatControlAngle, LongControl, clip_curvature, CurveSpeed, DesireHelper) "
        "and real opendbc Tesla CarController (apply_steer_angle_limits_vm + CANPacker); no GPU/OpenGL modeld vision."
      ),
      "juniper_fw_recognized": stack.juniper_fw_recognized,
      "detected_features": stack.detected_features,
      "camera_offset_supported": stack.camera_offset_supported,
      "lateral_buffer_active": stack.lateral_buffer_obj is not None,
      "runtime_s": round(runtime_s, 3),
    },
    "summary": {
      "total": len(results),
      "passed": passed,
      "warned": warned,
      "failed": failed,
    },
    "results": results,
  }

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  safe_branch = args.branch.replace("/", "__").replace(" ", "_")
  json_path = out_dir / f"{safe_branch}_report.json"
  md_path = out_dir / f"{safe_branch}_report.md"

  json_path.write_text(json.dumps(report, indent=2) + "\n")
  md_text = render_markdown(report)
  md_path.write_text(md_text + "\n")

  print(md_text)
  print(f"Saved JSON report: {json_path}")
  print(f"Saved MD report  : {md_path}")
  return 0 if failed == 0 else 1


if __name__ == "__main__":
  raise SystemExit(main())
