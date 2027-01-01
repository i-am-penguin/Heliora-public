# onnxruntime for the comma

AGNOS has no onnxruntime. This is the part of the official `onnxruntime` 1.32.0 wheel for Python 3.12 on 64-bit ARM Linux that
loading and running a model needs, unchanged, from https://pypi.org/project/onnxruntime/1.32.0/. MIT license, see
`onnxruntime/LICENSE` and `onnxruntime/ThirdPartyNotices.txt`.

`vision_runtime.py` uses it only where Python finds no other onnxruntime.
