#!/usr/bin/env python3
"""Check that a Heliora tree can run on a comma four before it is installed.

Off the device this checks the files. With --device, on the comma, it also loads every library, imports every process
and allocates a camera buffer, so a broken build is refused while the old software is still in place.
Only needs the standard library, except for the --device checks.
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"

# Build inputs. The comma runs the compiled models instead, and the big_ model needs an external GPU.
BUILD_ONLY = {
  "openpilot/selfdrive/modeld/models/big_driving_tinygrad.safetensors",
  "openpilot/selfdrive/modeld/models/big_driving_warp_1344x760_tinygrad.safetensors",
  "openpilot/selfdrive/modeld/models/big_driving_warp_1928x1208_tinygrad.safetensors",
  "openpilot/selfdrive/modeld/models/dmonitoring_model.onnx",
  "openpilot/selfdrive/modeld/models/driving_supercombo.onnx",
}

MPC = "openpilot/selfdrive/controls/lib/longitudinal_mpc_lib"
EXECUTABLES = (
  "openpilot/selfdrive/pandad/pandad",
  "openpilot/system/camerad/camerad",
  "openpilot/system/loggerd/bootlog",
  "openpilot/system/loggerd/encoderd",
  "openpilot/system/loggerd/loggerd",
)
PARAMS_LIBRARY = "openpilot/common/libparams_c.so"
LIBRARIES = (
  "msgq_repo/msgq/_ipc.cpython-312-aarch64-linux-gnu.so",
  "msgq_repo/msgq/visionipc/_visionipc.cpython-312-aarch64-linux-gnu.so",
  PARAMS_LIBRARY,
  "openpilot/selfdrive/locationd/models/generated/libcar.so",
  "openpilot/selfdrive/locationd/models/generated/libpose.so",
  f"{MPC}/acados_ocp_solver_pyx.so",
  f"{MPC}/c_generated_code/libacados.so",
  f"{MPC}/c_generated_code/libacados_ocp_solver_long.so",
  f"{MPC}/c_generated_code/libblasfeo.so",
  f"{MPC}/c_generated_code/libhpipm.so",
  f"{MPC}/c_generated_code/libqpOASES_e.so.3.1",
  "rednose_repo/rednose/helpers/ekf_sym_pyx.so",
)
# Not built here, so build_prebuilt.sh leaves it as it is. The detectors need it, and AGNOS has none
DETECTOR_RUNNER = "third_party/onnxruntime_comma/onnxruntime/capi/onnxruntime_pybind11_state.cpython-312-aarch64-linux-gnu.so"
# These allocate or import camera buffers
CAMERA_BUFFER_USERS = (EXECUTABLES[1], EXECUTABLES[3], LIBRARIES[1])
SCRIPTS = ("launch_openpilot.sh", "launch_chffrplus.sh", "openpilot/system/manager/manager.py")
LINKS = {"msgq": "msgq_repo/msgq", "opendbc": "opendbc_repo/opendbc", "rednose": "rednose_repo/rednose",
         "teleoprtc": "teleoprtc_repo/teleoprtc", "tinygrad": "tinygrad_repo/tinygrad"}


def is_aarch64_elf(path: Path) -> bool:
  with open(path, "rb") as f:
    header = f.read(20)
  return len(header) == 20 and header[:5] == b"\x7fELF\x02" and header[18:20] == b"\xb7\x00"


def lfs_pointers(root: Path) -> list[str]:
  found = []
  for directory, dirs, files in os.walk(root):
    if ".git" in dirs:
      dirs.remove(".git")
    for name in files:
      path = Path(directory, name)
      if path.is_symlink() or path.stat().st_size > 300:
        continue
      if path.read_bytes().startswith(LFS_POINTER):
        found.append(path.relative_to(root).as_posix())
  return sorted(found)


def check_files(root: Path) -> list[str]:
  problems = [f"Git LFS pointer instead of the real file: {p}" for p in lfs_pointers(root) if p not in BUILD_ONLY]
  problems += [f"missing file: {p}" for p in ("prebuilt", "git_src_commit", *SCRIPTS) if not (root / p).is_file()]

  for name in (*EXECUTABLES, *LIBRARIES, DETECTOR_RUNNER):
    path = root / name
    if not path.is_file():
      problems.append(f"missing binary: {name}")
    elif not is_aarch64_elf(path):
      problems.append(f"not an aarch64 binary: {name}")
    elif name in CAMERA_BUFFER_USERS:
      data = path.read_bytes()
      if b"/dev/dma_heap" in data or b"/dev/ion" not in data:
        problems.append(f"built for /dev/dma_heap, which AGNOS does not have, instead of /dev/ion: {name}")

  # CI can't load an aarch64 library, but the names of the params are readable in it. The compiler can turn
  # names of up to 15 characters into instructions, so only --device checks those
  params = root / PARAMS_LIBRARY
  keys = re.findall(r'^ *{"(\w+)", *{', (root / "openpilot/common/params_keys.h").read_text(), re.M)
  if params.is_file():
    names = set(params.read_bytes().split(b"\0"))
    if stale := sorted(k for k in keys if len(k) > 15 and k.encode() not in names):
      problems.append(f"{PARAMS_LIBRARY} was built before these params were added, run scripts/install/build_prebuilt.sh: {stale}")

  problems += [f"not executable: {p}" for p in EXECUTABLES + SCRIPTS if (root / p).is_file() and not os.access(root / p, os.X_OK)]
  return problems


# Each runs in its own process, since a native assert would end this one
LOAD_LIBRARIES = "import ctypes, sys\nfor p in sys.argv[1:]: ctypes.CDLL(p)"
CHECK_PARAMS = """
import re, sys
from openpilot.common.params import Params
keys = re.findall(r'^ *{"(\\w+)", *{', open("openpilot/common/params_keys.h").read(), re.M)
known = {k.decode() if isinstance(k, bytes) else k for k in Params().all_keys()}
missing = sorted(set(keys) - known)
sys.exit(f"libparams_c.so was built before these params were added: {missing}" if missing or not keys else 0)
"""
ALLOCATE_CAMERA_BUFFER = """
from msgq.visionipc import VisionIpcServer
server = VisionIpcServer("heliora_install_check")
server.create_buffers(0, 2, 1344, 760)
"""
IMPORT_PROCESSES = """
import importlib, sys, traceback
from openpilot.system.manager.process import PythonProcess
from openpilot.system.manager.process_config import managed_processes
failed = []
for p in managed_processes.values():
  if isinstance(p, PythonProcess) and p.enabled:
    try:
      importlib.import_module(p.module)
    except Exception:
      traceback.print_exc()
      failed.append(p.name)
sys.exit(f"processes that can't be imported: {failed}" if failed else 0)
"""


def check_device(root: Path) -> list[str]:
  problems = []
  for link, target in LINKS.items():  # launch_chffrplus.sh makes the same ones
    if not (root / link).exists():
      (root / link).symlink_to(target)
  env = os.environ | {"PYTHONPATH": str(root)}

  def run(what: str, *cmd: str) -> None:
    try:
      result = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=300)
      failed, output = result.returncode != 0, result.stdout + result.stderr
    except subprocess.TimeoutExpired:
      failed, output = True, "timed out"
    if failed:
      problems.append(f"{what}: {' | '.join(output.strip().splitlines()[-6:])}")

  for name in EXECUTABLES:
    result = subprocess.run(["ldd", str(root / name)], env=env, capture_output=True, text=True)
    problems += [f"{name}: {line.strip()}" for line in (result.stdout + result.stderr).splitlines() if "not found" in line]
  run("loading libraries", sys.executable, "-c", LOAD_LIBRARIES, *(str(root / p) for p in LIBRARIES))
  run("params", sys.executable, "-c", CHECK_PARAMS)
  run("allocating a camera buffer", sys.executable, "-c", ALLOCATE_CAMERA_BUFFER)
  run("importing processes", sys.executable, "-c", IMPORT_PROCESSES)
  return problems


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[2])
  parser.add_argument("--device", action="store_true", help="also run the checks that need a comma")
  parser.add_argument("--list-binaries", action="store_true", help="print the native binaries of a release and exit")
  args = parser.parse_args()
  if args.list_binaries:
    print("\n".join(EXECUTABLES + LIBRARIES))
    return 0
  root = args.root.resolve()

  problems = check_files(root)
  if args.device and not problems:
    problems = check_device(root)
  for p in problems:
    print(f" - {p}")
  print("RELEASE CHECK " + (f"FAIL: {len(problems)} problem(s)" if problems else "PASS"))
  return 1 if problems else 0


if __name__ == "__main__":
  sys.exit(main())
