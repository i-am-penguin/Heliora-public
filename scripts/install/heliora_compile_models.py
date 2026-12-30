#!/usr/bin/env python3
"""Compile Heliora's detectors on the comma, with the same compiler and flags as the driving model.

AGNOS has no onnxruntime, so an .onnx file can't run there, and the result only fits the comma's own GPU. The installer
does this for a new version if the car is off. Otherwise launch_chffrplus.sh does it in the background when the car is off.
A model that did not change is taken from the installed version. Only needs the standard library.

To add a detector: put it in openpilot/selfdrive/heliora/models/NAME.onnx and load it with modeld's load_model("NAME").
"""
import argparse
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

SOURCES = "openpilot/selfdrive/heliora/models"
COMPILED = "openpilot/selfdrive/modeld/models"
# These are loaded with onnxruntime, so they only run on a PC
PC_ONLY = {"heliora_traffic_lights", "heliora_uae_signs", "sunnypilot_sign_classifier", "sunnypilot_sign_cutter"}
INSTALLED = "/data/openpilot"
IS_OFFROAD = "/data/params/d/IsOffroad"
# As in openpilot/selfdrive/modeld/SConscript
COMMA_FLAGS = {"DEV": "QCOM:IR3", "IMAGE": "1", "FLOAT16": "1", "NOLOCALS": "1", "JIT_BATCH_SIZE": "0", "OPENPILOT_HACKS": "1"}
PC_FLAGS = {"DEV": "CPU:LLVM"}
TIMEOUT_S = 900
TRIES = 3


def car_is_off() -> bool:
  try:
    return Path(IS_OFFROAD).read_text().strip() == "1"
  except OSError:
    return False


def key(root: Path, source: Path, flags: dict[str, str]) -> str:
  """Changes with the model, the compiler and its flags"""
  h = hashlib.sha256(repr(sorted(flags.items())).encode())
  h.update(source.read_bytes())
  compiler = root / "tinygrad_repo/examples/openpilot"
  for path in sorted([*(root / "tinygrad_repo/tinygrad").rglob("*.py"), compiler / "compile_onnx.py", compiler / "helpers.py"]):
    h.update(path.relative_to(root).as_posix().encode() + path.read_bytes())
  return h.hexdigest()


def is_ready(out: Path, wanted: str) -> bool:
  stamp = Path(f"{out}.key")
  return out.is_file() and stamp.is_file() and stamp.read_text() == wanted


def finish(new: Path, out: Path, wanted: str) -> None:
  # The detector takes the file as soon as it is there, so it only gets its name once it is complete
  Path(f"{out}.key").write_text(wanted)
  new.replace(out)


def compile_model(root: Path, source: Path, out: Path, wanted: str, flags: dict[str, str], needs_car_off: bool) -> bool:
  new = Path(f"{out}.new")
  cmd = ["nice", sys.executable, "tinygrad_repo/examples/openpilot/compile_onnx.py", str(source), str(new), "--benchmark-runs", "1"]
  env = os.environ | flags | {"PYTHONPATH": str(root / "tinygrad_repo")}
  start = time.monotonic()
  p = subprocess.Popen(cmd, cwd=root, env=env, start_new_session=True)
  try:
    while p.poll() is None:
      if time.monotonic() - start > TIMEOUT_S or (needs_car_off and not car_is_off()):
        print(f"{source.stem}: stopped, {'the car is on' if needs_car_off and not car_is_off() else 'it took too long'}", flush=True)
        return False
      time.sleep(0.5)
    if p.returncode != 0 or not new.is_file():
      print(f"{source.stem}: the compiler failed ({p.returncode})", flush=True)
      return False
    finish(new, out, wanted)
    print(f"{source.stem}: compiled in {time.monotonic() - start:.0f} s", flush=True)
    return True
  finally:
    if p.poll() is None:
      os.killpg(p.pid, signal.SIGKILL)
      p.wait()
    new.unlink(missing_ok=True)


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("root", nargs="?", default=INSTALLED)
  parser.add_argument("--wait", action="store_true", help="wait until the car is off, and stop when it's turned on")
  args = parser.parse_args()
  root = Path(args.root).resolve()
  comma = Path("/AGNOS").exists()
  flags = COMMA_FLAGS if comma else PC_FLAGS

  todo = []
  for source in sorted((root / SOURCES).glob("*.onnx")):
    if source.stem in PC_ONLY:
      continue
    out = root / COMPILED / f"{source.stem}_tinygrad.safetensors"
    wanted = key(root, source, flags)
    installed = Path(INSTALLED) / COMPILED / out.name
    if is_ready(out, wanted):
      print(f"{source.stem}: ready", flush=True)
    elif is_ready(installed, wanted):
      new = Path(f"{out}.new")
      shutil.copyfile(installed, new)
      finish(new, out, wanted)
      print(f"{source.stem}: unchanged, taken from the installed version", flush=True)
    else:
      out.unlink(missing_ok=True)  # made from another model
      todo.append((source, out, wanted))

  tries = failed = 0
  while todo:
    if comma and not car_is_off():
      if not args.wait:
        print(f"the car is on; {len(todo)} detector(s) will be compiled when it's off", flush=True)
        return 1
      time.sleep(5)
      continue
    if compile_model(root, *todo[0], flags, needs_car_off=comma):
      todo.pop(0)
      tries = 0
    elif not comma or car_is_off():
      tries += 1
      if tries >= (TRIES if args.wait else 1):
        print(f"{todo.pop(0)[0].stem}: FAILED", flush=True)
        tries = 0
        failed += 1
  return 1 if failed else 0


if __name__ == "__main__":
  sys.exit(main())
