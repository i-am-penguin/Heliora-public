#!/usr/bin/env bash
# Compile the road object detector on the comma, without building anything else. The flags are those of modeld's SConscript.
# Run it over SSH, parked with the car off: the compiler needs the GPU, which the driving model uses while driving.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

model=openpilot/selfdrive/heliora/models/heliora_objects.onnx
out=openpilot/selfdrive/modeld/models/heliora_objects_tinygrad.safetensors

if [[ -f /AGNOS ]]; then
  if [[ "$(cat /data/params/d/IsOffroad 2>/dev/null)" != 1 ]]; then
    echo "Turn the car off first." >&2
    exit 1
  fi
  flags=(DEV=QCOM:IR3 IMAGE=1 FLOAT16=1 NOLOCALS=1 JIT_BATCH_SIZE=0 OPENPILOT_HACKS=1)
else
  echo "Not a comma: compiling for this PC, to try it out. Don't copy the result to the car." >&2
  flags=(DEV=CPU:LLVM)
fi

# The detector takes the file as soon as it is there, so it only gets its name once it is complete and checked.
trap 'rm -f "$out.new"' EXIT
env "${flags[@]}" PYTHONPATH="$PWD/tinygrad_repo" python3 tinygrad_repo/examples/openpilot/compile_onnx.py "$model" "$out.new" --benchmark-runs 1
mv "$out.new" "$out"
echo "Done: $out"
