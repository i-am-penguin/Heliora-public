#!/usr/bin/env python3
"""
Export / TensorRT engine build helper for Jetson Orin side/rear perception models.

Recommended permissive-license stack:
  - Vehicle detector: RT-DETR-R18 (Apache-2.0) or YOLOX-Nano (Apache-2.0)
  - Side lane detector: UFLD-v2 ResNet-18 (MIT)

Usage on Jetson Orin:
  python3 -m openpilot.system.heliora_multicam.export_onnx_trt \
    --onnx models/rtdetr_r18.onnx \
    --engine models/rtdetr_r18_fp16.engine \
    --fp16
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys


def build_trtexec_cmd(
  onnx_path: str,
  engine_path: str,
  fp16: bool = True,
  int8: bool = False,
  workspace_mb: int = 1024,
) -> list[str]:
  cmd = [
    "trtexec",
    f"--onnx={onnx_path}",
    f"--saveEngine={engine_path}",
    f"--memPoolSize=workspace:{workspace_mb}",
  ]
  if fp16:
    cmd.append("--fp16")
  if int8:
    cmd.append("--int8")
  return cmd


def main() -> int:
  parser = argparse.ArgumentParser(description="Compile ONNX perception model to Jetson TensorRT engine")
  parser.add_argument("--onnx", required=True, help="Input ONNX model path")
  parser.add_argument("--engine", required=True, help="Output TensorRT .engine path")
  parser.add_argument("--fp16", action="store_true", default=True)
  parser.add_argument("--int8", action="store_true", default=False)
  parser.add_argument("--workspace-mb", type=int, default=1024)
  parser.add_argument("--dry-run", action="store_true")
  args = parser.parse_args()

  cmd = build_trtexec_cmd(args.onnx, args.engine, fp16=args.fp16, int8=args.int8, workspace_mb=args.workspace_mb)
  print("TensorRT command:", " ".join(cmd))
  if args.dry_run:
    return 0
  if shutil.which("trtexec") is None:
    print("ERROR: trtexec not found (run this script on Jetson Orin with TensorRT installed).", file=sys.stderr)
    return 2
  return subprocess.call(cmd)


if __name__ == "__main__":
  raise SystemExit(main())
