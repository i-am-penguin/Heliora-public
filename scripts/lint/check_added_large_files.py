#!/usr/bin/env python3
import argparse
import math
import os
import subprocess


def lfs_files(filenames: list[str]) -> set[str]:
  if not filenames:
    return set()

  result = subprocess.run(
    ("git", "check-attr", "filter", "-z", "--stdin"),
    input="\0".join(filenames),
    check=True,
    capture_output=True,
    text=True,
  )
  fields = result.stdout.rstrip("\0").split("\0") if result.stdout else []
  return {fields[i] for i in range(0, len(fields), 3) if fields[i + 2] == "lfs"}


# Fork detector weights and the UAE maps are stored as regular git objects because this fork's
# LFS objects are not in comma's Hugging Face bucket.
ALLOWED_LARGE_FILES = {
  "openpilot/selfdrive/heliora/data/al_ain_map.pmtiles",
  "openpilot/selfdrive/heliora/data/uae_nav_graph.json.gz",
  "openpilot/system/heliora_multicam/models/heliora_yolox_nano.onnx",
  "openpilot/system/heliora_multicam/models/yolox_nano.onnx",
}

# Build outputs for the car, tracked because the device runs this tree without building it.
ALLOWED_LARGE_FILES |= {
  "openpilot/common/hardware/comma/updater",
  "openpilot/common/libparams_c.so",
  "openpilot/selfdrive/controls/lib/longitudinal_mpc_lib/acados_ocp_solver_pyx.so",
  "openpilot/selfdrive/controls/lib/longitudinal_mpc_lib/c_generated_code/libacados.so",
  "openpilot/selfdrive/controls/lib/longitudinal_mpc_lib/c_generated_code/libacados_ocp_solver_long.so",
  "openpilot/selfdrive/controls/lib/longitudinal_mpc_lib/c_generated_code/libblasfeo.so",
  "openpilot/selfdrive/controls/lib/longitudinal_mpc_lib/c_generated_code/libhpipm.so",
  "openpilot/selfdrive/controls/lib/longitudinal_mpc_lib/c_generated_code/libqpOASES_e.so.3.1",
  "openpilot/selfdrive/locationd/models/generated/libcar.so",
  "openpilot/selfdrive/locationd/models/generated/libpose.so",
  "openpilot/selfdrive/modeld/models/dm_warp_1344x760_tinygrad.safetensors",
  "openpilot/selfdrive/modeld/models/dm_warp_1928x1208_tinygrad.safetensors",
  "openpilot/selfdrive/modeld/models/dmonitoring_model_tinygrad.safetensors",
  "openpilot/selfdrive/modeld/models/driving_tinygrad.safetensors",
  "openpilot/selfdrive/modeld/models/driving_warp_1344x760_tinygrad.safetensors",
  "openpilot/selfdrive/modeld/models/driving_warp_1928x1208_tinygrad.safetensors",
  "openpilot/selfdrive/pandad/pandad",
  "openpilot/system/camerad/camerad",
  "openpilot/system/loggerd/bootlog",
  "openpilot/system/loggerd/encoderd",
  "openpilot/system/loggerd/loggerd",
}


# The UI's images, fonts and sounds. The comma clones without Git LFS, so they are stored in git.
ALLOWED_LARGE_DIRS = ("openpilot/selfdrive/assets/", "docs/assets/")


def check_added_large_files(filenames: list[str], max_kb: int) -> int:
  failed = False
  ignored = lfs_files(filenames)
  # Fork-only detector weights are stored as regular git blobs so CI can fetch them
  # without the openpilot Hugging Face LFS bucket.
  ignored.update({
    "openpilot/system/heliora_multicam/models/heliora_yolox_nano.onnx",
    "openpilot/system/heliora_multicam/models/yolox_nano.onnx",
  })
  for filename in filenames:
    if filename in ignored or filename in ALLOWED_LARGE_FILES or filename.startswith(ALLOWED_LARGE_DIRS):
      continue
    # Fork-only Heliora ONNX weights are stored in git, not LFS, because CI
    # fetches LFS from the openpilot Hugging Face bucket.
    if filename.startswith("openpilot/selfdrive/heliora/models/") and filename.endswith(".onnx"):
      continue

    size_kb = math.ceil(os.stat(filename).st_size / 1024)
    if size_kb > max_kb:
      print(f"{filename} ({size_kb} KB) exceeds {max_kb} KB.")
      failed = True

  return int(failed)


def main() -> int:
  parser = argparse.ArgumentParser(description="Check that tracked files do not exceed a size limit.")
  parser.add_argument("filenames", nargs="*")
  parser.add_argument("--maxkb", type=int, default=500, help="maximum allowable size in KiB")
  args = parser.parse_args()
  return check_added_large_files(args.filenames, args.maxkb)


if __name__ == "__main__":
  raise SystemExit(main())
