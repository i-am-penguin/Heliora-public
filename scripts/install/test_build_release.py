import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_release
import heliora_verify_release as verify

ROOT = Path(__file__).parents[2]
NEEDED = [
  *verify.EXECUTABLES, *verify.LIBRARIES, *verify.SCRIPTS, verify.DETECTOR_RUNNER, "prebuilt", "INSTALL.md",
  "openpilot/selfdrive/modeld/models/driving_tinygrad.safetensors",
  "openpilot/selfdrive/modeld/models/dmonitoring_model_tinygrad.safetensors",
  "panda/board/obj/panda_h7.bin.signed",
  "tinygrad_repo/examples/openpilot/helpers.py",
  "tools/heliora_tapbox/protocol.py",
  "openpilot/selfdrive/heliora/models/heliora_objects.onnx",
  "openpilot/selfdrive/heliora/models/heliora_cones.onnx",
  "openpilot/selfdrive/heliora/models/heliora_uae_signs.onnx",
]


def tracked() -> list[str]:
  return subprocess.check_output(["git", "-C", ROOT, "ls-files", "-z"], text=True).split("\0")[:-1]


def test_release_keeps_what_the_comma_needs():
  files = set(tracked())
  scripts = re.search(r"HELIORA_SCRIPTS=\((.*?)\)", (ROOT / "scripts/install/heliora_common.sh").read_text(), re.S)[1].split()
  for path in NEEDED + [f"scripts/install/{s}" for s in scripts]:
    assert path in files and not build_release.is_unused(path), path


def test_no_kept_file_imports_a_removed_one():
  files = tracked()
  removed = [f for f in files if build_release.is_unused(f)]
  kept = [f for f in files if not build_release.is_unused(f)]
  assert len(removed) > 1000
  assert build_release.broken_imports(kept, removed, lambda p: (ROOT / p).read_text()) == []


def test_finds_a_broken_import():
  read = {"openpilot/a.py": "def f():\n  from openpilot.tests.b import c\n"}.get
  assert build_release.broken_imports(["openpilot/a.py"], ["openpilot/tests/b.py"], read) == ["openpilot/a.py imports openpilot/tests/b.py"]
