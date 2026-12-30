import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import heliora_compile_models as cm

COMPILER = """
import sys, time
time.sleep({seconds})
if {fails}: sys.exit(1)
open(sys.argv[2], "wb").write(b"compiled " + open(sys.argv[1], "rb").read())
"""


@pytest.fixture
def comma(tmp_path, monkeypatch):
  monkeypatch.setattr(cm, "IS_OFFROAD", str(tmp_path / "IsOffroad"))
  monkeypatch.setattr(cm, "INSTALLED", str(tmp_path / "installed"))
  real = Path.exists
  monkeypatch.setattr(Path, "exists", lambda p: str(p) == "/AGNOS" or real(p))
  (tmp_path / "IsOffroad").write_text("1")
  return tmp_path


def make_tree(root, model=b"objects", seconds=0., fails=False):
  for d in (cm.SOURCES, cm.COMPILED, "tinygrad_repo/tinygrad", "tinygrad_repo/examples/openpilot"):
    (root / d).mkdir(parents=True, exist_ok=True)
  (root / cm.SOURCES / "heliora_objects.onnx").write_bytes(model)
  (root / cm.SOURCES / "heliora_uae_signs.onnx").write_bytes(b"needs onnxruntime")
  (root / "tinygrad_repo/examples/openpilot/helpers.py").touch()
  (root / "tinygrad_repo/examples/openpilot/compile_onnx.py").write_text(COMPILER.format(seconds=seconds, fails=fails))
  return root / cm.COMPILED / "heliora_objects_tinygrad.safetensors"


def run(monkeypatch, root, *args):
  monkeypatch.setattr(sys, "argv", ["compile", str(root), *args])
  return cm.main()


def test_compiles_once(comma, monkeypatch, capfd):
  out = make_tree(comma / "new")
  assert run(monkeypatch, comma / "new") == 0
  assert out.read_bytes() == b"compiled objects"
  assert sorted(p.name for p in out.parent.iterdir()) == [out.name, f"{out.name}.key"]
  assert run(monkeypatch, comma / "new") == 0
  assert "heliora_objects: ready" in capfd.readouterr().out


def test_takes_only_an_unchanged_model_from_the_installed_version(comma, monkeypatch):
  make_tree(comma / "installed")
  assert run(monkeypatch, comma / "installed") == 0
  same = make_tree(comma / "same", fails=False)
  monkeypatch.setattr(cm, "compile_model", lambda *a, **k: pytest.fail("compiled again"))
  assert run(monkeypatch, comma / "same") == 0 and same.read_bytes() == b"compiled objects"
  monkeypatch.undo()


def test_a_new_model_replaces_the_old_one(comma, monkeypatch):
  make_tree(comma / "installed")
  assert run(monkeypatch, comma / "installed") == 0
  out = make_tree(comma / "installed", model=b"better")
  assert run(monkeypatch, comma / "installed") == 0
  assert out.read_bytes() == b"compiled better"


def test_does_not_compile_while_the_car_is_on(comma, monkeypatch):
  (comma / "IsOffroad").write_text("0")
  out = make_tree(comma / "new")
  assert run(monkeypatch, comma / "new") == 1
  assert not out.exists()


def test_stops_when_the_car_is_turned_on_and_goes_on_later(comma, monkeypatch, capfd):
  out = make_tree(comma / "new", seconds=2)
  sleep = time.sleep
  monkeypatch.setattr(cm.time, "sleep", lambda s: sleep(min(s, 0.1)))
  threading.Timer(1, lambda: (comma / "IsOffroad").write_text("0")).start()
  threading.Timer(3, lambda: (comma / "IsOffroad").write_text("1")).start()
  assert run(monkeypatch, comma / "new", "--wait") == 0
  assert "stopped, the car is on" in capfd.readouterr().out and out.exists()


def test_a_failure_leaves_nothing_behind(comma, monkeypatch):
  out = make_tree(comma / "new", fails=True)
  assert run(monkeypatch, comma / "new") == 1
  assert run(monkeypatch, comma / "new", "--wait") == 1
  assert list(out.parent.iterdir()) == []


def test_flags_are_those_of_the_driving_model():
  sconscript = (Path(__file__).parents[2] / "openpilot/selfdrive/modeld/SConscript").read_text()
  assert f"tg_flags = '{' '.join(f'{k}={v}' for k, v in cm.COMMA_FLAGS.items())}'" in sconscript
