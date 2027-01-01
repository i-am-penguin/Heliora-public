#!/usr/bin/env python3
"""Make heliora_objects.onnx from the YOLOX-Nano that Megvii published: only the picture size changes, every weight stays as it is.

  python tools/heliora_object_det/make_model.py yolox_nano.onnx openpilot/selfdrive/heliora/models/heliora_objects.onnx

yolox_nano.onnx: https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx
"""
from __future__ import annotations

import sys

import onnx

from openpilot.selfdrive.controls.lib.heliora_detector.yolox import VIEW_H, VIEW_W


def main(src: str, out: str) -> None:
  model = onnx.load(src)
  for dim, size in zip(model.graph.input[0].type.tensor_type.shape.dim, (1, 3, VIEW_H, VIEW_W), strict=True):
    dim.dim_value = size
  cells = sum((VIEW_H // s) * (VIEW_W // s) for s in (8, 16, 32))
  model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = cells
  del model.graph.value_info[:]
  onnx.checker.check_model(onnx.shape_inference.infer_shapes(model, strict_mode=True), full_check=True)
  onnx.save(model, out)


if __name__ == "__main__":
  main(*sys.argv[1:])
