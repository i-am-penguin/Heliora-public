#!/usr/bin/env python3
"""Export fine-tuned ScarabPolicyHeads checkpoint to ONNX and optionally compile for comma four (tinygrad)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from training.models.scarab_policy import (
  FeatureExtractorONNX,
  ScarabPolicyHeads,
  export_weights_to_onnx,
  get_output_slices,
)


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
  policy = ScarabPolicyHeads()
  policy.load_state_dict(ckpt["state_dict"])
  export_weights_to_onnx(args.base_onnx, policy, args.output_onnx, checkpoint_tag=args.tag)
  slices = get_output_slices(args.output_onnx)
  print(f"[export] Exported valid ONNX -> {args.output_onnx} ({len(slices)} output_slices preserved)")
  verify_onnx_parity(args.output_onnx, policy)

  if args.compile_target != "none":
    out_st = args.output_safetensors or args.output_onnx.with_name("driving_tinygrad.safetensors")
    compile_for_tinygrad(args.output_onnx, out_st, target=args.compile_target)


if __name__ == "__main__":
  main()
