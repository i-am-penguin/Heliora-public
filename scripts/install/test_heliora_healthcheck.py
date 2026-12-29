import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import openpilot.cereal.messaging as messaging
from openpilot.common.params import Params

sys.path.insert(0, str(Path(__file__).parent))
import heliora_healthcheck as healthcheck
import heliora_lfs_fetch as lfs_fetch
import heliora_verify_release as verify

POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:{}\nsize {}\n"


@pytest.fixture
def device(monkeypatch):
  """Publishes what the comma does: pandaStates at 10 Hz, the others at 2 Hz and never in the same instant"""
  monkeypatch.setenv("OPENPILOT_PREFIX", f"health{os.getpid()}")
  Path("/dev/shm", f"msgq_health{os.getpid()}").mkdir(exist_ok=True)
  monkeypatch.setattr(healthcheck, "_pgrep_running", lambda name: True)
  state = {"dead": (), "started": False, "ignition": False, "safety": "noOutput"}
  done = threading.Event()

  def publish():
    pm = messaging.PubMaster(["managerState", "pandaStates", "deviceState"])
    for i in range(10000):
      if done.wait(0.05):
        return
      if i % 2 == 0:
        msg = messaging.new_message("pandaStates", 1)
        msg.pandaStates[0].safetyModel = state["safety"]
        msg.pandaStates[0].ignitionCan = state["ignition"]
        pm.send("pandaStates", msg)
      elif i % 10 == 1:
        msg = messaging.new_message("deviceState")
        msg.deviceState.started = state["started"]
        pm.send("deviceState", msg)
      elif i % 10 == 5:
        msg = messaging.new_message("managerState")
        names = [n for n in healthcheck.ALWAYS_REQUIRED + healthcheck.ONROAD_REQUIRED if n != "manager"]
        msg.managerState.processes = [{"name": n, "running": n not in state["dead"], "shouldBeRunning": True} for n in names]
        pm.send("managerState", msg)

  thread = threading.Thread(target=publish)
  thread.start()
  yield state
  done.set()
  thread.join()


def test_healthy_when_messages_never_arrive_together(device):
  start = time.monotonic()
  assert healthcheck.check_with_cereal(15) == (True, [])
  assert time.monotonic() - start < 5


def test_dead_camerad_fails(device):
  device["dead"] = ("camerad",)
  ok, problems = healthcheck.check_with_cereal(3)
  assert not ok and "camerad" in problems[0]


def test_slow_start_is_not_a_failure(device):
  device["dead"] = ("ui", "pandad")
  timer = threading.Timer(3, lambda: device.update(dead=()))
  timer.start()
  assert healthcheck.check_with_cereal(15) == (True, [])


def test_says_why_it_stays_offroad(device, capsys):
  device["ignition"] = True
  Params().put("HelioraOnroadBlockers", "completed_training", block=True)
  ok, _ = healthcheck.check_with_cereal(15)
  out = capsys.readouterr().out
  assert ok and "stays offroad because of: completed_training" in out and "training guide" in out


def test_no_messages(monkeypatch):
  monkeypatch.setenv("OPENPILOT_PREFIX", "health_empty")
  Path("/dev/shm/msgq_health_empty").mkdir(exist_ok=True)
  ok, problems = healthcheck.check_with_cereal(1)
  assert not ok and problems == ["timed out waiting for managerState, pandaStates, deviceState"]


def test_lfs_fetch(tmp_path, monkeypatch):
  import hashlib
  tree, backup = tmp_path / "new", tmp_path / "backup"
  data = b"real image"
  for root in (tree, backup):
    root.mkdir()
  (backup / "a.png").write_bytes(data)
  (tree / "launch_openpilot.sh").touch()
  (tree / "a.png").write_text(POINTER.format(hashlib.sha256(data).hexdigest(), len(data)))
  unused = tree / sorted(verify.BUILD_ONLY)[0]
  unused.parent.mkdir(parents=True)
  unused.write_text(POINTER.format("0" * 64, 5))
  subprocess.run(["git", "init", "-q", tree], check=True)
  subprocess.run(["git", "-C", tree, "add", "."], check=True)

  monkeypatch.setattr(lfs_fetch, "LOCAL_TREES", (str(backup),))
  monkeypatch.setattr(lfs_fetch, "SERVERS", ())
  monkeypatch.setattr(sys, "argv", ["fetch", str(tree)])
  assert lfs_fetch.main() == 0
  assert (tree / "a.png").read_bytes() == data
  assert verify.lfs_pointers(tree) == []
  assert "build" not in subprocess.check_output(["git", "-C", tree, "status", "--short"], text=True)

  (tree / "b.png").write_text(POINTER.format("1" * 64, 5))
  assert lfs_fetch.main() == 1
