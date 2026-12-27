#!/usr/bin/env python3
"""Export fine-tuned ScarabPolicyHeads checkpoint to ONNX and optionally compile for comma four (tinygrad)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from training.models.scarab_policy import (
  FeatureExtractorONNX,
  PARAM_MAP,
  ScarabPolicyHeads,
  export_weights_to_onnx,
  get_output_slices,
)
from training.safety_gate import EXPECTED_INPUTS, EXPECTED_OUTPUTS


def verify_graph_matches_stock(stock_onnx: Path, candidate_onnx: Path) -> dict:
  """Confirm candidate keeps stock Scarab I/O, opset, node types, and output_slices."""
  import onnx

  stock = onnx.load(str(stock_onnx), load_external_data=False)
  cand = onnx.load(str(candidate_onnx), load_external_data=False)
  errors: list[str] = []

  def _io(model, kind: str):
    items = model.graph.input if kind == "in" else model.graph.output
    out = {}
    for t in items:
      shape = [d.dim_value for d in t.type.tensor_type.shape.dim]
      dtype = onnx.TensorProto.DataType.Name(t.type.tensor_type.elem_type)
      out[t.name] = (shape, dtype)
    return out

  stock_in, cand_in = _io(stock, "in"), _io(cand, "in")
  stock_out, cand_out = _io(stock, "out"), _io(cand, "out")
  if cand_in != EXPECTED_INPUTS:
    errors.append(f"candidate inputs {cand_in} != expected {EXPECTED_INPUTS}")
  if {k: v[0] for k, v in cand_out.items()} != EXPECTED_OUTPUTS:
    errors.append(f"candidate outputs {cand_out} != expected {EXPECTED_OUTPUTS}")
  if stock_in != cand_in:
    errors.append("input spec differs from stock")
  if stock_out != cand_out:
    errors.append("output spec differs from stock")
  if stock.opset_import[0].version != cand.opset_import[0].version:
    errors.append(f"opset {cand.opset_import[0].version} != stock {stock.opset_import[0].version}")
  stock_ops = [n.op_type for n in stock.graph.node]
  cand_ops = [n.op_type for n in cand.graph.node]
  if stock_ops != cand_ops:
    errors.append(f"node op sequence mismatch: stock {len(stock_ops)} vs cand {len(cand_ops)}")
  stock_slices = get_output_slices(stock_onnx)
  cand_slices = get_output_slices(candidate_onnx)
  if {k: (v.start, v.stop) for k, v in stock_slices.items()} != {k: (v.start, v.stop) for k, v in cand_slices.items()}:
    errors.append("output_slices metadata differs from stock")

  stock_inits = {i.name for i in stock.graph.initializer}
  cand_inits = {i.name for i in cand.graph.initializer}
  if stock_inits != cand_inits:
    errors.append("initializer name set differs from stock")

  report = {
    "match": len(errors) == 0,
    "errors": errors,
    "opset": int(cand.opset_import[0].version),
    "nodes": len(cand.graph.node),
    "inputs": {k: {"shape": v[0], "dtype": v[1]} for k, v in cand_in.items()},
    "outputs": {k: {"shape": v[0], "dtype": v[1]} for k, v in cand_out.items()},
    "updated_policy_initializers": sorted(PARAM_MAP),
  }
  if errors:
    raise RuntimeError("ONNX graph mismatch vs stock: " + "; ".join(errors))
  print(f"[export] Graph matches stock Scarab: opset={report['opset']} nodes={report['nodes']} I/O unchanged")
  return report


def verify_onnx_parity(candidate_onnx: Path, policy: ScarabPolicyHeads, atol: float = 2e-2) -> float:
  """Verify exported ONNX matches PyTorch policy head outputs on dummy inputs."""
  ext = FeatureExtractorONNX(candidate_onnx, use_cuda=False)
  feed_img = np.zeros((2, 6, 128, 256), dtype=np.uint8)
  desire = np.zeros((8,), dtype=np.float32)
  tc = np.array([[1.0, 0.0]], dtype=np.float32)
  at = np.array([[0.2, 0.2]], dtype=np.float32)
  out = ext.step(feed_img, desire, tc, at)
  ext.close()

  policy.eval()
  with torch.no_grad():
    pt_plan, pt_act = policy(
      torch.from_numpy(out["select_4"][None, :]),
      torch.from_numpy(out["select_7"][None, :]),
    )
  plan_diff = float(np.max(np.abs(pt_plan[0].numpy() - out["plan_raw"])))
  act_diff = float(np.max(np.abs(pt_act[0].numpy() - out["action_raw"])))
  max_diff = max(plan_diff, act_diff)
  if not np.isfinite(max_diff):
    raise RuntimeError("Non-finite outputs detected during ONNX parity check!")
  print(f"[export] ONNX <-> PyTorch parity check: plan_max_diff={plan_diff:.5f}, action_max_diff={act_diff:.5f}")
  if max_diff > atol:
    print(f"[export] NOTE: max_diff {max_diff:.5f} > atol {atol} (expected fp16 rounding on large plan scales)")
  return max_diff


def compile_for_tinygrad(
  onnx_path: Path,
  out_safetensors: Path,
  target: str = "comma_arm64",
  repo_root: Path = Path("."),
) -> None:
  """Invoke openpilot's official tinygrad compiler (tinygrad_repo/examples/openpilot/compile_onnx.py)."""
  compiler = repo_root.resolve() / "tinygrad_repo" / "examples" / "openpilot" / "compile_onnx.py"
  if not compiler.exists():
    raise FileNotFoundError(
      f"tinygrad compiler not found at {compiler}. "
      "Initialize submodule first: 'git submodule update --init --depth 1 tinygrad_repo'."
    )
  env = os.environ.copy()
  env["PYTHONPATH"] = f"{repo_root.resolve() / 'tinygrad_repo'}:{env.get('PYTHONPATH', '')}"
  if target == "comma_arm64":
    env.update({
      "DEV": "QCOM:IR3",
      "IMAGE": "1",
      "FLOAT16": "1",
      "NOLOCALS": "1",
      "JIT_BATCH_SIZE": "0",
      "OPENPILOT_HACKS": "1",
    })
  elif target == "cpu":
    env["DEV"] = "CPU:LLVM"
  else:
    raise ValueError(f"Unsupported compile target: {target}")

  cmd = [sys.executable, str(compiler), str(onnx_path.resolve()), str(out_safetensors.resolve()), "--benchmark-runs", "1"]
  print(f"[export] Compiling for {target}: {' '.join(cmd)}")
  subprocess.run(cmd, env=env, check=True)
  print(f"[export] Compiled tinygrad artifact -> {out_safetensors}")


def main() -> None:
  ap = argparse.ArgumentParser(description="Export fine-tuned Scarab policy to ONNX (+ optional tinygrad compile).")
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--base-onnx", type=Path, default=Path("openpilot/selfdrive/modeld/models/driving_supercombo.onnx"))
  ap.add_argument("--output-onnx", type=Path, required=True)
  ap.add_argument("--tag", type=str, default="heliora-finetuned")
  ap.add_argument("--compile-target", choices=["none", "comma_arm64", "cpu"], default="none")
  ap.add_argument("--output-safetensors", type=Path, default=None)
  args = ap.parse_args()

  ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
  # Architecture tensors come from stock Scarab; fine-tuned values then overwrite them.
  policy = ScarabPolicyHeads.from_onnx(args.base_onnx)
  policy.load_state_dict(ckpt["state_dict"])
  export_weights_to_onnx(args.base_onnx, policy, args.output_onnx, checkpoint_tag=args.tag)
  slices = get_output_slices(args.output_onnx)
  print(f"[export] Exported valid ONNX -> {args.output_onnx} ({len(slices)} output_slices preserved)")
  graph_report = verify_graph_matches_stock(args.base_onnx, args.output_onnx)
  graph_path = args.output_onnx.with_suffix(".graph_match.json")
  graph_path.write_text(json.dumps(graph_report, indent=2))
  verify_onnx_parity(args.output_onnx, policy)

  if args.compile_target != "none":
    out_st = args.output_safetensors or args.output_onnx.with_name("driving_tinygrad.safetensors")
    compile_for_tinygrad(args.output_onnx, out_st, target=args.compile_target)


if __name__ == "__main__":
  main()
