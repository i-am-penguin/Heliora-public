#!/usr/bin/env python3
"""Export a fine-tuned YOLOX-Nano checkpoint to ONNX (416x416, TensorRT-ready)."""
from __future__ import annotations

import argparse
import os
import sys

import torch


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--ckpt", required=True)
  p.add_argument("--yolox-root", default="/tmp/yolox/YOLOX")
  p.add_argument("--out", default="openpilot/system/heliora_multicam/models/heliora_yolox_nano.onnx")
  args = p.parse_args()

  sys.path.insert(0, args.yolox_root)
  from yolox.exp import get_exp
  from yolox.models.network_blocks import SiLU
  from yolox.utils import replace_module

  exp = get_exp(None, "yolox-nano")
  model = exp.get_model()
  ck = torch.load(args.ckpt, map_location="cpu")
  model.load_state_dict(ck["model"] if "model" in ck else ck)
  model.eval()
  model = replace_module(model, torch.nn.SiLU, SiLU)
  model.head.decode_in_inference = False
  dummy = torch.randn(1, 3, 416, 416)
  os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
  torch.onnx.export(
    model, dummy, args.out,
    input_names=["images"], output_names=["output"],
    opset_version=11, dynamo=False,
  )
  print("exported", args.out, "bytes", os.path.getsize(args.out))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
