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
  if "ghost_swerve" in report:
    gs = report["ghost_swerve"]["summary"]
    lines.extend(["", "## Ghost swerves", "",
                  f"**{'PASS' if gs['passed'] else 'FAIL'}**: {gs['ghost_swerves']} ghost-swerve runs in {gs['runs']} runs (required: 0).", ""])
    if gs.get("scenarios"):
      lines.extend(["| Scenario | Mode | Ghost swerves | Near misses | Max deviation (m) |", "|---|---|---:|---:|---:|"])
      for row in gs["scenarios"]:
        dev = "—" if row["max_deviation_m"] is None else f"{row['max_deviation_m']:.3f}"
        lines.append(f"| {bt}{row['scenario']}{bt} | {row['mode']} | {row['ghost_swerves']} | {row['near_misses']} | {dev} |")
  return "\n".join(lines)


def main() -> int:
  parser = argparse.ArgumentParser(description="Run Heliora headless simulation validation suite")
  parser.add_argument("--branch", default="master", help="Branch name label for report")
  parser.add_argument("--target-repo", default=str(REPO_ROOT_SUITE), help="Path to checked-out target branch repo")
  parser.add_argument("--ghost-swerve", action="store_true", help="also run the ghost-swerve gate; requires exactly zero ghost swerves")
  parser.add_argument("--ghost-swerve-seeds", type=int, default=3)
  parser.add_argument("--out-dir", default=str(REPO_ROOT_SUITE / "sim_reports"), help="Output directory for JSON + MD reports")
  args = parser.parse_args()

  t0 = time.perf_counter()
  stack = load_branch_stack()
  scenarios = build_scenarios()

  results = [run_scenario(spec, stack) for spec in scenarios]
  results.append(run_route_replay_check(stack))
  results.extend(run_uae_perception_scenarios(stack))
  ghost_report = None
  ghost_failed = 0
  if args.ghost_swerve:
    import tempfile
    target = Path(args.target_repo).resolve()
    ghost_script = target / "tools" / "heliora_sim" / "ghost_swerve_scenarios.py"
    with tempfile.TemporaryDirectory(prefix="heliora-ghost-") as tmp:
      ghost_path = Path(tmp) / "report.json"
      env = {**os.environ, "HELIORA_TARGET_REPO": str(target),
             "PYTHONPATH": os.pathsep.join([str(target), str(target / "opendbc_repo"), str(REPO_ROOT_SUITE), os.environ.get("PYTHONPATH", "")])}
      if ghost_script.exists():
        proc = subprocess.run([sys.executable, str(ghost_script), "--seeds", str(args.ghost_swerve_seeds), "--mode", "both",
                               "--workers", str(min(4, os.cpu_count() or 1)), "--json", str(ghost_path)], cwd=str(target), env=env, check=False)
        if ghost_path.exists():
          ghost_report = json.loads(ghost_path.read_text())
        else:
          ghost_report = {"summary": {"passed": False, "ghost_swerves": 0, "runs": 0}, "results": []}
        ghost_ok = proc.returncode == 0 and ghost_report["summary"]["passed"]
      else:
        ghost_report = {"summary": {"passed": False, "ghost_swerves": 0, "runs": 0}, "results": []}
        ghost_ok = False
    if not ghost_ok:
      ghost_failed = max(1, sum(bool(r.get("ghost_swerve") or r.get("problems")) for r in ghost_report["results"]))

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
      "total": len(results) + (len(ghost_report["results"]) if ghost_report is not None else 0),
      "passed": passed + (sum(not (r.get("ghost_swerve") or r.get("problems")) for r in ghost_report["results"]) if ghost_report is not None else 0),
      "warned": warned,
      "failed": failed + ghost_failed,
    },
    "results": results,
  }

  out_dir = Path(args.out_dir)
  if ghost_report is not None:
    report["ghost_swerve"] = ghost_report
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
  return 0 if failed == 0 and ghost_failed == 0 else 1


if __name__ == "__main__":
  raise SystemExit(main())
