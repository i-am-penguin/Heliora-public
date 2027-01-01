#!/usr/bin/env python3
"""Write heliora_cones.onnx: the published LibreYOLO26 nano for Objects365 at the size of the detector's views. Nothing is trained.

  pip install libreyolo onnx
  python tools/heliora_object_det/export_cones.py openpilot/selfdrive/heliora/models/heliora_cones.onnx
"""
import shutil
import sys

from libreyolo import LibreYOLO

WEIGHTS = "LibreYOLO26n-obj365.pt"  # downloaded from huggingface.co/LibreYOLO/LibreYOLO26n-obj365, Apache-2.0
CONE_CLASSES = {48: "Barrel/bucket", 66: "Traffic cone"}  # CONE_CLASSES in heliora_detector/cones.py

if __name__ == "__main__":
  model = LibreYOLO(WEIGHTS, device="cpu")
  assert all(model.names[i] == name for i, name in CONE_CLASSES.items())
  shutil.copy(str(model.export(format="onnx", imgsz=(256, 640))), sys.argv[1])
