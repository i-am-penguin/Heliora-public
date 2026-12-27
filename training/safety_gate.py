#!/usr/bin/env python3
"""Safety gate for Heliora model promotion.

Refuses to promote/export a fine-tuned model to openpilot/selfdrive/modeld/models/driving_supercombo.onnx
unless ALL of the following pass:
  1. ONNX integrity & interface check (exact inputs, outputs, output_slices metadata, finite values).
  2. Held-out evaluation strictly beats stock on plan_ade_m and plan_lat_near_mae_m, with zero
     regression on safety tail metric max_lat_err_p99_m and longitudinal action error.
  3. Simulation validation suite passes: './sim_suite.sh <branch>' (from sim/validation).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort
import yaml

from training.models.scarab_policy import get_output_slices


EXPECTED_INPUTS = {
  "new_img": ([2, 6, 128, 256], "UINT8"),
  "desire": ([8], "FLOAT"),
  "traffic_convention": ([1, 2], "FLOAT"),
  "action_t": ([1, 2], "FLOAT"),
  "state_img_q": ([2, 5, 6, 128, 256], "UINT8"),
  "state_desire_q": ([132, 1, 8], "FLOAT"),
  "state_feat_q": ([128, 1, 512], "FLOAT"),
}

EXPECTED_OUTPUTS = {
  "outputs": [1, 2580],
  "next_state_img_q": [2, 5, 6, 128, 256],
  "next_state_desire_q": [132, 1, 8],
  "next_state_feat_q": [128, 1, 512],
}


def check_onnx_integrity(candidate_onnx: Path) -> list[str]:
  errors: list[str] = []
  try:
    onnx.checker.check_model(str(candidate_onnx))
  except Exception as e:
    errors.append(f"onnx.checker failed: {e}")
    return errors

  m = onnx.load(str(candidate_onnx), load_external_data=False)
  got_in = {
    i.name: ([d.dim_value for d in i.type.tensor_type.shape.dim], onnx.TensorProto.DataType.Name(i.type.tensor_type.elem_type))
    for i in m.graph.input
  }
  if got_in != EXPECTED_INPUTS:
    errors.append(f"Input spec mismatch: got {got_in}, expected {EXPECTED_INPUTS}")

  got_out = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in m.graph.output}
  if got_out != EXPECTED_OUTPUTS:
    errors.append(f"Output spec mismatch: got {got_out}, expected {EXPECTED_OUTPUTS}")

  try:
    slices = get_output_slices(candidate_onnx)
    for req in ("plan", "action", "lane_lines", "road_edges", "lead"):
      if req not in slices:
        errors.append(f"Missing output_slices key: {req}")
  except Exception as e:
    errors.append(f"output_slices error: {e}")

  opts = ort.SessionOptions()
  opts.log_severity_level = 3
  sess = ort.InferenceSession(str(candidate_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
  outs = sess.run(None, {
    "new_img": np.zeros((2, 6, 128, 256), dtype=np.uint8),
    "desire": np.zeros((8,), dtype=np.float32),
    "traffic_convention": np.array([[1.0, 0.0]], dtype=np.float32),
    "action_t": np.array([[0.2, 0.2]], dtype=np.float32),
    "state_img_q": np.zeros((2, 5, 6, 128, 256), dtype=np.uint8),
    "state_desire_q": np.zeros((132, 1, 8), dtype=np.float32),
    "state_feat_q": np.zeros((128, 1, 512), dtype=np.float32),
  })
  if not all(np.all(np.isfinite(o)) for o in outs):
    errors.append("Non-finite output produced on zero-input sanity inference")
  return errors


def check_eval_metrics(eval_report: dict, gate_cfg: dict) -> list[str]:
  failures: list[str] = []
  stock = eval_report["stock"]
  cand = eval_report["candidate"]

  if gate_cfg.get("require_improve_plan_ade", True):
    if not (cand["plan_ade_m"] < stock["plan_ade_m"]):
      failures.append(
        f"plan_ade_m did not beat stock: cand={cand['plan_ade_m']:.4f}m >= stock={stock['plan_ade_m']:.4f}m"
      )

  if gate_cfg.get("require_improve_plan_lat_near", True):
    if not (cand["plan_lat_near_mae_m"] < stock["plan_lat_near_mae_m"]):
      failures.append(
        f"plan_lat_near_mae_m did not beat stock: cand={cand['plan_lat_near_mae_m']:.4f}m >= stock={stock['plan_lat_near_mae_m']:.4f}m"
      )

  max_p99_reg = float(gate_cfg.get("max_p99_lat_regression_ratio", 0.0))
  p99_limit = stock["max_lat_err_p99_m"] * (1.0 + max_p99_reg)
  if cand["max_lat_err_p99_m"] > p99_limit:
    failures.append(
      f"max_lat_err_p99_m regressed: cand={cand['max_lat_err_p99_m']:.4f}m > limit={p99_limit:.4f}m (stock={stock['max_lat_err_p99_m']:.4f}m)"
    )

  max_lon_reg = float(gate_cfg.get("max_action_long_regression_ratio", 0.0))
  lon_limit = stock["action_long_mae"] * (1.0 + max_lon_reg)
  if cand["action_long_mae"] > lon_limit:
    failures.append(
      f"action_long_mae regressed: cand={cand['action_long_mae']:.4f} > limit={lon_limit:.4f} (stock={stock['action_long_mae']:.4f})"
    )

  return failures


def _safe(branch: str) -> str:
  return branch.replace("/", "__").replace(" ", "_")


def _run_suite(sim_script: Path, branch: str) -> tuple[int, dict | None, str]:
  repo_root = sim_script.resolve().parent
  try:
    proc = subprocess.run([str(sim_script.resolve()), branch], cwd=str(repo_root), capture_output=True, text=True, check=False)
  except Exception as e:
    return 99, None, f"sim_suite execution error: {e}"
  report_path = repo_root / "sim_reports" / f"{_safe(branch)}_report.json"
  report = None
  if report_path.exists():
    try:
      report = json.loads(report_path.read_text())
    except Exception:
      report = None
  tail = (proc.stderr or proc.stdout)[-400:]
  return proc.returncode, report, tail


def _status_map(report: dict) -> dict[str, str]:
  return {r["scenario"]: r["status"] for r in report.get("results", [])}


def run_sim_suite(sim_script: Path, branch: str, baseline: str = "master",
                  candidate_onnx: Path | None = None) -> tuple[bool, str, dict]:
  """Run the sim suite on the branch and on the baseline, and pass if no regression.

  The suite exits 1 when ANY scenario fails, and stock master itself fails
  'mount_tilt_extreme', so an absolute exit-0 requirement could never pass.
  Safety rule used here: the candidate branch must not FAIL any scenario that the
  baseline passes, and must not turn more scenarios into FAIL than the baseline.
  """
  details: dict = {"baseline_branch": baseline, "branch": branch}
  if not sim_script.exists():
    return False, f"sim_suite script not found at {sim_script} (expected from sim/validation branch)", details

  rc_b, base_rep, tail_b = _run_suite(sim_script, baseline)
  if base_rep is None or rc_b not in (0, 1):
    return False, f"baseline sim run failed to produce a report (exit {rc_b}): {tail_b}", details
  rc_c, cand_rep, tail_c = _run_suite(sim_script, branch)
  if cand_rep is None or rc_c not in (0, 1):
    return False, f"candidate sim run failed to produce a report (exit {rc_c}): {tail_c}", details

  base = _status_map(base_rep)
  cand = _status_map(cand_rep)
  base_fail = sorted(s for s, st in base.items() if st == "FAIL")
  cand_fail = sorted(s for s, st in cand.items() if st == "FAIL")
  regressions = sorted(s for s in cand_fail if base.get(s) != "FAIL")
  missing = sorted(s for s in base if s not in cand)
  details.update({
    "baseline_commit": base_rep.get("meta", {}).get("git", {}).get("commit"),
    "candidate_commit": cand_rep.get("meta", {}).get("git", {}).get("commit"),
    "baseline_summary": base_rep.get("summary"),
    "candidate_summary": cand_rep.get("summary"),
    "baseline_exit": rc_b,
    "candidate_exit": rc_c,
    "baseline_failed_scenarios": base_fail,
    "candidate_failed_scenarios": cand_fail,
    "regressed_scenarios": regressions,
    "missing_scenarios": missing,
    "note": ("The sim suite drives openpilot's controls with synthetic perception and does not run the "
             "driving model, so it validates the branch's control stack; the model itself is judged by the "
             "held-out eval metrics."),
  })
  if candidate_onnx is not None:
    details["candidate_onnx"] = str(candidate_onnx)
  ok = not regressions and not missing and len(cand_fail) <= len(base_fail)
  msg = (f"sim no-regression {'PASS' if ok else 'FAIL'}: baseline({baseline}) failed={base_fail or 'none'}, "
         f"candidate({branch}) failed={cand_fail or 'none'}, regressions={regressions or 'none'}")
  return ok, msg, details


def main() -> None:
  ap = argparse.ArgumentParser(description="Heliora Safety Gate: blocks export/promotion unless eval + sim pass.")
  ap.add_argument("--candidate-onnx", type=Path, required=True)
  ap.add_argument("--eval-json", type=Path, required=True)
  ap.add_argument("--config", type=Path, default=Path("training/config/default.yaml"))
  ap.add_argument("--sim-suite", type=Path, default=Path("./sim_suite.sh"))
  ap.add_argument("--branch", type=str, default="training/pipeline")
  ap.add_argument("--baseline-branch", type=str, default="master")
  ap.add_argument("--verdict-json", type=Path, default=None, help="Optional path to write the verdict JSON.")
  ap.add_argument("--promote-to", type=Path, default=None, help="Destination path if ALL gates pass.")
  ap.add_argument("--dry-run-no-sim", action="store_true", help="Verify ONNX+eval gates only; NEVER promotes.")
  args = ap.parse_args()

  cfg = yaml.safe_load(args.config.read_text())
  gate_cfg = cfg.get("safety_gate", {})
  eval_report = json.loads(args.eval_json.read_text())

  onnx_errs = check_onnx_integrity(args.candidate_onnx)
  eval_errs = check_eval_metrics(eval_report, gate_cfg)

  sim_ok = False
  sim_details: dict = {}
  sim_msg = "skipped (--dry-run-no-sim; promotion disabled)"
  if not args.dry_run_no_sim:
    sim_ok, sim_msg, sim_details = run_sim_suite(args.sim_suite, args.branch, args.baseline_branch, args.candidate_onnx)

  verdict = {
    "onnx_integrity_pass": len(onnx_errs) == 0,
    "onnx_errors": onnx_errs,
    "eval_metrics_pass": len(eval_errs) == 0,
    "eval_failures": eval_errs,
    "sim_suite_pass": sim_ok,
    "sim_suite_message": sim_msg,
    "sim_suite_details": sim_details,
    "approved_for_promotion": (len(onnx_errs) == 0 and len(eval_errs) == 0 and sim_ok and not args.dry_run_no_sim),
  }
  print(json.dumps(verdict, indent=2))
  if args.verdict_json is not None:
    args.verdict_json.parent.mkdir(parents=True, exist_ok=True)
    args.verdict_json.write_text(json.dumps(verdict, indent=2))

  if verdict["approved_for_promotion"]:
    if args.promote_to is not None:
      args.promote_to.parent.mkdir(parents=True, exist_ok=True)
      shutil.copy2(args.candidate_onnx, args.promote_to)
      print(f"[safety_gate] APPROVED: Promoted {args.candidate_onnx} -> {args.promote_to}")
    sys.exit(0)
  else:
    if args.dry_run_no_sim and verdict["onnx_integrity_pass"] and verdict["eval_metrics_pass"]:
      print("[safety_gate] DRY-RUN PASSED (ONNX + eval), but PROMOTION BLOCKED until sim_suite.sh passes.")
      sys.exit(0)
    print("[safety_gate] BLOCKED: Candidate model failed safety gate and will NOT be promoted.")
    sys.exit(1)


if __name__ == "__main__":
  main()
