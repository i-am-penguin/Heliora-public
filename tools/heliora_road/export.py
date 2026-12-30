#!/usr/bin/env python3
"""Makes heliora_road.onnx: the published PIDNet-S for a smaller image. The weights stay as they are.

Needs the onnx package. Download the ONNX release listed in https://huggingface.co/qualcomm/PidNet and unzip it first.
"""
import argparse

import onnx
from onnx import numpy_helper

from openpilot.selfdrive.heliora.road_vision import HEIGHT, MODEL_PATH, STRIDE, WIDTH

SOURCE_HEIGHT, SOURCE_WIDTH = 1024, 2048


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("source", help="pidnet.onnx, with pidnet.data next to it")
  parser.add_argument("--out", default=str(MODEL_PATH))
  args = parser.parse_args()

  model = onnx.load(args.source)
  graph = model.graph
  sizes = {node.input[3] for node in graph.node if node.op_type == "Resize"}
  for constant in graph.initializer:
    if constant.name in sizes:
      size = numpy_helper.to_array(constant).copy()
      size[2], size[3] = size[2] * HEIGHT // SOURCE_HEIGHT, size[3] * WIDTH // SOURCE_WIDTH
      constant.CopyFrom(numpy_helper.from_array(size, constant.name))
  for value, scale in ((graph.input[0], 1), (graph.output[0], STRIDE)):
    dims = value.type.tensor_type.shape.dim
    dims[2].dim_value, dims[3].dim_value = HEIGHT // scale, WIDTH // scale
  del graph.value_info[:]
  onnx.checker.check_model(model)
  onnx.save(model, args.out)


if __name__ == "__main__":
  main()
