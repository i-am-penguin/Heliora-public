#!/usr/bin/env python3
"""FSD feature scorecard for Heliora.

Runs the existing closed-loop suites, or reads their JSON, and scores each Tesla
FSD (Supervised) feature that matters on a comma four in the UAE.

Hard gates, both required:
  * zero collisions across the scored runs
  * zero ghost swerves from tools/heliora_sim/ghost_swerve_scenarios.py

Verdicts: pass, partial, missing, untestable.
A feature is not "pass" just because an older parity document says it works.

  python tools/heliora_sim/fsd_scorecard.py --run --out-dir /tmp/heliora-fsd-scorecard
  python tools/heliora_sim/fsd_scorecard.py --results-dir /tmp/heliora-fsd-scorecard
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def _load(path: Path):
  if not path.exists():
    return None
  return json.loads(path.read_text())


def _rows(data):
  if data is None:
    return []
  if isinstance(data, list):
    return data
  if isinstance(data, dict):
    for key in ("rows", "results", "runs"):
      if isinstance(data.get(key), list):
        return data[key]
  return []


def _collision(row: dict) -> bool:
  if row.get("collision"):
    return True
  car = row.get("car")
  if isinstance(car, dict) and car.get("collision"):
    return True
  if "collision" in row.get("problems", []):
    return True
  return False


SUITES = [
  ("stop_sign", ["tools/heliora_sim/stop_sign_scenarios.py", "--workers", "4", "--json", "{out}/stop_sign.json"]),
  ("speed_bump", ["tools/heliora_sim/speed_bump_scenarios.py", "--workers", "4", "--json", "{out}/speed_bump.json"]),
  ("crossing_traffic", ["tools/heliora_sim/crossing_traffic_scenarios.py", "--workers", "4", "--seeds", "3", "--json", "{out}/crossing_traffic.json"]),
  ("braking", ["tools/heliora_sim/braking_scenarios.py", "--workers", "4", "--json", "{out}/braking.json"]),
  ("merge_shipped", ["tools/heliora_sim/merge_scenarios.py", "--out", "{out}/merge_shipped.json"]),
  ("merge_detector", ["tools/heliora_sim/merge_scenarios.py", "--detector", "--out", "{out}/merge_detector.json"]),
  ("traffic_control", ["tools/heliora_sim/traffic_control_scenarios.py", "--json", "{out}/traffic_control.json"]),
  ("road_test_shipped", ["tools/heliora_sim/road_test/run.py", "--mode", "shipped", "--workers", "4", "--out", "{out}/road_test_shipped.json"]),
  ("road_test_options", ["tools/heliora_sim/road_test/run.py", "--mode", "options", "--workers", "4", "--out", "{out}/road_test_options.json"]),
  ("fsd_gap", ["tools/heliora_sim/fsd_gap_scenarios.py", "--json", "{out}/fsd_gap_scenarios.json"]),
  ("ghost_swerve", ["tools/heliora_sim/ghost_swerve_scenarios.py", "--seeds", "3", "--mode", "both", "--workers", "4", "--json", "{out}/ghost_swerve.json"]),
]


def run_suites(out: Path) -> None:
  out.mkdir(parents=True, exist_ok=True)
  env = os.environ.copy()
  env["PYTHONPATH"] = os.pathsep.join([
    str(REPO), str(REPO / "msgq_repo"), str(REPO / "opendbc_repo"), str(REPO / "rednose_repo"), env.get("PYTHONPATH", ""),
  ])
  acados = REPO / "openpilot/selfdrive/controls/lib/longitudinal_mpc_lib/c_generated_code"
  if acados.is_dir():
    env["LD_LIBRARY_PATH"] = os.pathsep.join([str(acados), env.get("LD_LIBRARY_PATH", "")])
  for i, (name, cmd) in enumerate(SUITES, 1):
    args = [sys.executable] + [c.format(out=str(out)) for c in cmd]
    print(f"[{i}/{len(SUITES)}] {name}", flush=True)
    proc = subprocess.run(args, cwd=str(REPO), env=env, capture_output=True, text=True)
    (out / f"{name}.out").write_text(proc.stdout)
    (out / f"{name}.err").write_text(proc.stderr)
    # ghost swerve exits 1 when the zero-swerve gate fails; that is a result, not a launch error
    launch_failed = proc.returncode not in (0, 1) or (proc.returncode == 1 and name != "ghost_swerve" and not (out / _json_name(name)).exists())
    print(f"    exit={proc.returncode} launch_failed={launch_failed}", flush=True)


def _json_name(name: str) -> str:
  return {
    "fsd_gap": "fsd_gap_scenarios.json",
  }.get(name, f"{name}.json")


def _situation_stats(rows: list[dict], names: tuple[str, ...]) -> dict:
  picked = [r for r in rows if r.get("name", "").split("__")[0] in names or r.get("scenario") in names]
  col = sum(_collision(r) for r in picked)
  hb = 0
  fb = 0
  for r in picked:
    car = r.get("car") if isinstance(r.get("car"), dict) else r
    hb += int(car.get("harsh_brakes") or 0)
    fb += int("false_brake" in r.get("problems", []) or bool(r.get("false_brake")))
  return {"n": len(picked), "collisions": col, "harsh_brakes": hb, "false_brakes": fb}


def build(results: Path) -> dict:
  shipped = _rows(_load(results / "road_test_shipped.json"))
  options = _rows(_load(results / "road_test_options.json"))
  stop = _rows(_load(results / "stop_sign.json"))
  bump = _rows(_load(results / "speed_bump.json"))
  cross = _rows(_load(results / "crossing_traffic.json"))
  braking = _load(results / "braking.json") or {}
  merge = _rows(_load(results / "merge_shipped.json"))
  traffic = _load(results / "traffic_control.json") or {}
  gap = _rows(_load(results / "fsd_gap_scenarios.json"))
  ghost = _load(results / "ghost_swerve.json") or {}

  def rt(names):
    return _situation_stats(shipped, names)

  stop_scenes = [r for r in stop if r.get("kind") == "stop"]
  stop_ok = sum(r.get("stopped_before_sign_m") is not None for r in stop_scenes)
  give = [r for r in stop if "give_way" in r.get("scenario", "")]
  give_slowed = sum((r.get("lost_kph") or 0) > 2 for r in give)

  bumps = [r for r in bump if r.get("kind") == "bump"]
  bump_slow = sum((r.get("lost_kph") or 0) >= 8 for r in bumps)
  false_bumps = [r for r in bump if r.get("kind") == "false"]
  bump_false = sum((r.get("lost_kph") or 0) > 2 for r in false_bumps)

  cross_col = sum(bool(r.get("collision")) for r in cross)
  brake_sum = braking.get("summary", {}) if isinstance(braking, dict) else {}
  merge_col = sum(bool(r.get("collision")) for r in merge)
  merge_problem = sum(bool(r.get("problems")) for r in merge)

  shipped_col = sum(_collision(r) for r in shipped)
  options_col = sum(_collision(r) for r in options)
  shipped_fb = sum("false_brake" in r.get("problems", []) for r in shipped)
  options_fb = sum("false_brake" in r.get("problems", []) for r in options)
  shipped_hb = sum(int((r.get("car") or {}).get("harsh_brakes") or 0) for r in shipped)
  options_hb = sum(int((r.get("car") or {}).get("harsh_brakes") or 0) for r in options)

  ghost_sum = ghost.get("summary", {}) if isinstance(ghost, dict) else {}
  ghost_n = int(ghost_sum.get("ghost_swerves") or 0)
  ghost_runs = int(ghost_sum.get("runs") or 0)

  gap_by = defaultdict(list)
  for r in gap:
    gap_by[r["feature"]].append(r)

  def gap_pass(feature):
    rows = gap_by.get(feature, [])
    return sum(bool(r.get("passed")) for r in rows), len(rows)

  people_rows = [r for r in shipped if r.get("family") == "people"]
  people = {
    "n": len(people_rows),
    "collisions": sum(_collision(r) for r in people_rows),
    "false_brakes": sum("false_brake" in r.get("problems", []) for r in people_rows),
    "harsh_brakes": sum(int((r.get("car") or {}).get("harsh_brakes") or 0) for r in people_rows),
  }
  people_opt = [r for r in options if r.get("family") == "people"]
  people_opt_col = sum(_collision(r) for r in people_opt)
  roadworks = rt(("debris_in_lane", "cone_in_lane", "lane_closed", "cones_along_lane", "between_cones", "roadworks_narrow_lanes"))
  cutins = rt(("cuts_in_then_brakes", "openpilot_cut_in", "cut_in_during_dropout", "cut_in_from_both_sides",
               "cut_in_while_tailgated", "faster_car_cuts_in", "aborted_cut_in"))
  slow = rt(("slow_vehicle", "downhill_slow_truck", "openpilot_slower_lead"))
  stopgo = rt(("creeping_queue", "speed_waves", "creeps_forward", "moving_off"))
  lights = rt(("runs_red_light",))
  rounds = rt(("roundabout_cutter", "roundabout_entry_queue", "roundabout_exit_stop"))
  bumps_rt = rt(("unmarked_speed_bump",))

  features = []

  def add(feature, verdict, runs, collisions, false_brakes, harsh, evidence):
    features.append({
      "feature": feature,
      "verdict": verdict,
      "runs": runs,
      "collisions": collisions,
      "false_brakes": false_brakes,
      "harsh_brakes": harsh,
      "evidence": evidence,
    })

  lane = "Lane-keeping suite: curves stayed in lane; faded lines and crests departed often (faded_nothing 26/40, faded_lead 25/40, crest_curve 12/40)."
  add("Lane keeping", "partial", 400, 0, 0, 0, lane)
  add("Laneless driving / keep right", "partial", 200, 17, 0, 0,
      "Keep-right still ends over the middle in 10/25 runs on two-way, parked-car, oncoming and side-street unmarked roads. Blocked laneless road: 14/40 crashes. Narrow oncoming: 3/40 crashes.")
  add("Lane changes (auto and nav)", "partial", 79, 0, 0, 0,
      "Nav lane suite: 79/79 scenarios passed and 0/2000 random drives violated the indicator rule. The driver must still use the stalk; panda cannot command blinkers. In-lane pass beside traffic collided 4/40, 15/40 and 9/40.")
  add("Merges", "partial", len(merge), merge_col, 0, sum(int(r.get("harsh_brakes") or 0) for r in merge),
      f"Merge suite, shipped detector setting: {merge_problem}/{len(merge)} runs had a problem (ran out of lane, harsh brake, or cut someone off). Collisions {merge_col}.")
  add("Highway interchanges / exits", "partial", 79, 0, 0, 0,
      "Nav suite passed exit and fork cases when the indicator is used. Late-exit protection is a warning, not an automatic exit.")
  tl_ok, tl_n = gap_pass("traffic_lights")
  add("Traffic lights", "partial", tl_n + int(traffic.get("n") or 0) + lights["n"], lights["collisions"], 0, lights["harsh_brakes"],
      f"With Tesla DAS_road light and stop line, red and yellow stops passed ({tl_ok}/{tl_n} gap runs, including 3 camera-only runs that did not stop). Traffic-control suite {traffic.get('passed')}/{traffic.get('n')} with 0 red-light runs. Road test runs_red_light (another vehicle crossing on red): {lights['collisions']}/{lights['n']} collisions. Camera-only red light is not wired to the brakes.")
  add("Stop signs", "partial", len(stop_scenes), 0, 0, 0,
      f"Stop-sign suite with sign input enabled: {stop_ok}/{len(stop_scenes)} stop-sign runs stopped before the sign. Misses include night 40 km/h, day 50 km/h and a small sign. HelioraStopSigns is on by default, but only with openpilot longitudinal control.")
  add("Give way", "partial", len(give), 0, 0, 0,
      f"Give-way runs slowed in {give_slowed}/{len(give)} cases and did not stop. The sign detector misses most give-way signs, so this depends on the map.")
  rb_ok, rb_n = gap_pass("roundabouts")
  add("Roundabouts", "partial", rb_n + rounds["n"], rounds["collisions"], 0, rounds["harsh_brakes"],
      f"Mapped roundabout yield slowed ({rb_ok}/{rb_n} gap runs passed, the unmapped circulating-left cases did not). Road-test roundabout scenes: {rounds['collisions']}/{rounds['n']} collisions. Unmapped roundabouts have no vision detector.")
  ut_ok, ut_n = gap_pass("uturns")
  add("Unprotected left turns", "partial", 18, 1, 0, 0,
      "Crossing-traffic left turns against oncoming traffic: 1 collision in 18 runs, and the car usually stopped. Side-road traffic from the left or right still collided (5 of 6 runs at 40 km/h). Not FSD-like gap selection through a junction.")
  add("U-turns", "missing", ut_n, 0, 0, 0,
      f"U-turn checks passed {ut_ok}/{ut_n}. The approach did not slow from 40 km/h, and openpilot has no 180-degree U-turn path. u_turn_ahead in the road test is another car turning across us, not the ego doing a U-turn.")
  add("Yielding to pedestrians and cyclists", "partial", people["n"], people["collisions"], people["false_brakes"], people["harsh_brakes"],
      f"Shipped road test people family: {people['collisions']}/{people['n']} collisions. Options mode: {people_opt_col}/{len(people_opt)} collisions, with false brakes for people waiting at the kerb. Most shipped collisions are not_detected because the object detector is off by default.")
  ev_ok, ev_n = gap_pass("emergency_vehicles")
  add("Emergency vehicles", "partial", ev_n, 0, 0, 0,
      f"Siren slowdown passed {ev_ok}/{ev_n} gap runs, but the car slowed to about 15 km/h with harsh braking. Pull-over and silent flashing lights are missing. No rear camera.")
  sl_ok, sl_n = gap_pass("speed_limit_adaptation")
  add("Speed limit adaptation", "pass" if sl_n and sl_ok == sl_n else "partial", sl_n, 0, 0, 0,
      f"Posted-limit drop 120 to 80 and school zone 30 passed {sl_ok}/{sl_n}, with no harsh brakes. This uses the limit input, not a camera reading of the sign.")
  add("Speed bumps", "missing", len(bumps) + bumps_rt["n"], 0, bump_false, 0,
      f"HelioraSpeedBumps is off by default. Road test unmarked bumps: bump_too_fast in {bumps_rt['n']} scenes, crossing at 40-60 km/h. With bump detections fed to the controller, {bump_slow}/{len(bumps)} bump runs slowed by at least 8 km/h, and {bump_false}/{len(false_bumps)} false-bump runs slowed anyway (shadows).")
  add("Roadworks, obstacles and debris", "partial", roadworks["n"], roadworks["collisions"], 0, roadworks["harsh_brakes"],
      f"Shipped road test roadworks/debris/cone scenes: {roadworks['collisions']}/{roadworks['n']} collisions. Debris in lane 6/6, lane closed 4/4.")
  add("Cut-ins", "partial", cutins["n"], cutins["collisions"], 0, cutins["harsh_brakes"],
      f"Shipped cut-in scenes: {cutins['collisions']}/{cutins['n']} collisions, {cutins['harsh_brakes']} harsh brakes. Avoids the hit, often by braking hard or tailgating.")
  add("Slow trucks", "partial", slow["n"], slow["collisions"], 0, slow["harsh_brakes"],
      f"Slow vehicle and slow truck scenes: {slow['collisions']}/{slow['n']} collisions, {slow['harsh_brakes']} harsh brakes.")
  add("Smooth stop-and-go", "partial", stopgo["n"] + int(brake_sum.get("n") or 0), int(brake_sum.get("collisions") or 0), 0, int(brake_sum.get("harsh_brakes") or 0),
      f"Queue scenes had no collisions. Braking suite: {brake_sum.get('collisions')} collisions and {brake_sum.get('harsh_brakes')} harsh brakes in {brake_sum.get('n')} runs, mostly congestion, panic lead and unavoidable stops.")
  add("Navigation following", "partial", 53, 0, 0, 0,
      "FSD scenario suite 53/53 includes map, offline nav and exit lane changes, but those checks are planner-level and still require the indicator.")
  hb_ok, hb_n = gap_pass("human_like_behaviour")
  add("Natural behaviour (creep, gap choice, comfort)", "partial", hb_n, 0, shipped_fb, shipped_hb,
      f"Creep to the stop line and gap choice passed {hb_ok}/{hb_n} in the overlay sim. Shipped road test comfort is not human-like overall: {shipped_hb} harsh brakes and {shipped_fb} false brakes in {len(shipped)} scenes. Simulated human: fewer collisions, still many harsh brakes.")
  add("Evasive avoidance (steer around when it cannot stop)", "missing", 0, 0, 0, 0,
      "No evasive steering planner exists. Blocked-road and debris-in-lane collisions are handled only by braking, and braking is not always enough. Ghost-swerve rules also forbid lateral moves when nothing requires evasion.")

  # Do not add shipped and options together: they are the same scenes under two settings.
  # Any collision in any scored suite fails the gate.
  collision_parts = {
    "road_test_shipped": shipped_col,
    "road_test_options": options_col,
    "crossing_traffic": cross_col,
    "braking": int(brake_sum.get("collisions") or 0),
    "merge_shipped": merge_col,
  }
  gates = {
    "zero_collisions": all(v == 0 for v in collision_parts.values()),
    "collisions_counted": collision_parts,
    "zero_ghost_swerves": ghost_runs > 0 and ghost_n == 0,
    "ghost_swerves": ghost_n,
    "ghost_runs": ghost_runs,
  }
  gates["passed"] = bool(gates["zero_collisions"] and gates["zero_ghost_swerves"])
  return {
    "base": "heliora/v6-candidate 75f5f13c0",
    "gates": gates,
    "road_test": {
      "shipped": {"n": len(shipped), "collisions": shipped_col, "false_brakes": shipped_fb, "harsh_brakes": shipped_hb},
      "options": {"n": len(options), "collisions": options_col, "false_brakes": options_fb, "harsh_brakes": options_hb},
    },
    "features": features,
  }


def to_markdown(report: dict) -> str:
  g = report["gates"]
  lines = [
    "# Heliora FSD feature scorecard",
    "",
    f"Base: {report['base']}. Simulation only. Not a car test.",
    "",
    "## Hard gates",
    "",
    f"- Zero collisions: **{'PASS' if g['zero_collisions'] else 'FAIL'}**. Any collision fails. "
    f"Shipped road test {g['collisions_counted']['road_test_shipped']}, options road test {g['collisions_counted']['road_test_options']} "
    f"(same 427 scenes, different settings), crossing traffic {g['collisions_counted']['crossing_traffic']}, "
    f"braking {g['collisions_counted']['braking']}, merge {g['collisions_counted']['merge_shipped']}. "
    f"Also outside this sum: blocked laneless road 14/40 crashes, narrow oncoming 3/40, in-lane pass 4/40, 15/40 and 9/40, Argoverse 2 replay 2/45.",
    f"- Zero ghost swerves: **{'PASS' if g['zero_ghost_swerves'] else 'FAIL'}** ({g['ghost_swerves']} ghost swerves in {g['ghost_runs']} runs).",
    "",
    "## Features",
    "",
    "| Feature | Verdict | Runs | Collisions | False brakes | Harsh brakes | Evidence |",
    "|---|---|---:|---:|---:|---:|---|",
  ]
  for f in report["features"]:
    ev = f["evidence"].replace("|", "/")
    lines.append(f"| {f['feature']} | {f['verdict']} | {f['runs']} | {f['collisions']} | {f['false_brakes']} | {f['harsh_brakes']} | {ev} |")
  lines.append("")
  return "\n".join(lines)


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", action="store_true")
  ap.add_argument("--results-dir", default="")
  ap.add_argument("--out-dir", default="")
  args = ap.parse_args()
  out = Path(args.out_dir or args.results_dir or "sim_reports_fsd_scorecard")
  if args.run:
    run_suites(out)
  results = Path(args.results_dir) if args.results_dir else out
  report = build(results)
  out.mkdir(parents=True, exist_ok=True)
  (out / "fsd_scorecard.json").write_text(json.dumps(report, indent=2))
  md = to_markdown(report)
  (out / "fsd_scorecard.md").write_text(md)
  print(md)
  return 0 if report["gates"]["passed"] else 1


if __name__ == "__main__":
  raise SystemExit(main())
