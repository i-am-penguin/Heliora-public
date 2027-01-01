import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import openpilot.cereal.messaging as messaging
from msgq.visionipc import VisionIpcServer
from openpilot.common.params import Params

sys.path.insert(0, str(Path(__file__).parent))
import heliora_healthcheck as healthcheck
import heliora_lfs_fetch as lfs_fetch
import heliora_verify_release as verify

POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:{}\nsize {}\n"


@pytest.fixture
def device(monkeypatch):
  """Publishes what the comma does: cameras and models at 20 Hz, pandaStates at 10 Hz, the others at 2 Hz and never in the same instant"""
  monkeypatch.setenv("OPENPILOT_PREFIX", f"health{os.getpid()}")
  Path("/dev/shm", f"msgq_health{os.getpid()}").mkdir(exist_ok=True)
  monkeypatch.setattr(healthcheck, "_pgrep_running", lambda name: True)
  state = {"dead": (), "started": False, "ignition": False, "safety": "noOutput", "silent": (), "blank": (), "faults": (), "interrupts": 0,
           "detector": None, "dropped": 0.}
  done = threading.Event()

  def publish():
    pm = messaging.PubMaster(["managerState", "pandaStates", "deviceState", *healthcheck.ONROAD_FEEDS, *healthcheck.DETECTORS])
    vipc = VisionIpcServer("camerad")
    for _, stream in healthcheck.ONROAD_FEEDS.values():
      if stream is not None:
        vipc.create_buffers(stream, 4, 64, 32)
    vipc.start_listener()
    image = bytes(range(256)) * 12
    start = time.monotonic()
    for i in range(10000):
      if done.wait(max(0., start + i * 0.05 - time.monotonic())):
        return
      if state["started"]:
        for service, (_, stream) in healthcheck.ONROAD_FEEDS.items():
          if service in state["silent"]:
            continue
          msg = messaging.new_message(service)
          getattr(msg, service).frameId = i
          if service == "modelV2":
            msg.modelV2.frameDropPerc = state["dropped"]
          pm.send(service, msg)
          if stream is not None:
            vipc.send(stream, bytes(len(image)) if service in state["blank"] else image, i, 0, 0)
        if state["detector"] is not None:
          msg = messaging.new_message("helioraObjectTracks")
          msg.helioraObjectTracks.available, msg.helioraObjectTracks.fallbackReason = state["detector"]
          pm.send("helioraObjectTracks", msg)
      if i % 2 == 0:
        msg = messaging.new_message("pandaStates", 1)
        msg.pandaStates[0].safetyModel = "tesla" if state["started"] else state["safety"]
        msg.pandaStates[0].ignitionCan = state["ignition"]
        msg.pandaStates[0].faults = list(state["faults"])
        msg.pandaStates[0].faultStatus = "faultTemp" if state["faults"] else "none"
        msg.pandaStates[0].canState1.irq0CallRate = state["interrupts"]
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


def test_onroad_without_a_camera_fails(device):
  device.update(ignition=True, started=True)
  assert healthcheck.check_with_cereal(15) == (True, [])
  device["silent"] = ("wideRoadCameraState",)
  time.sleep(1)
  assert healthcheck.check_with_cereal(3) == (False, ["nothing from the wide road camera"])


def test_parked_check(device, capsys):
  # the driver turns the car on after starting the check
  timer = threading.Timer(2, lambda: device.update(ignition=True, started=True))
  timer.start()
  assert healthcheck.check_parked(20, 10, 3), capsys.readouterr().out
  out = capsys.readouterr().out
  assert "FAIL" not in out and all(f"PASS  {name}: 2" in out or f"PASS  {name}: 1" in out for name, _ in healthcheck.ONROAD_FEEDS.values())


def test_parked_check_says_when_speed_control_is_off(device, capsys):
  from opendbc.car.structs import car
  device.update(ignition=True, started=True)
  for speed_control in (False, True):
    Params().put("CarParams", car.CarParams.new_message(openpilotLongitudinalControl=speed_control).to_bytes(), block=True)
    assert healthcheck.check_parked(10, 3, 2)
    out = capsys.readouterr().out
    assert ("NOT WORKING  Speed control is off" in out) != speed_control
    assert "NOT WORKING  Tesla's stop sign" in out, "no messages from the car in this test"


def test_parked_check_names_each_broken_camera(device, capsys):
  device.update(ignition=True, started=True, silent=("wideRoadCameraState",), blank=("cabinCameraState",))
  assert not healthcheck.check_parked(10, 3, 2)
  out = capsys.readouterr().out
  assert "FAIL  wide road camera: nothing received" in out and "FAIL  cabin camera: the image is blank" in out
  assert "PASS  road camera" in out and "PASS  panda" in out


def test_parked_check_says_what_blocks_onroad(device, capsys):
  device["ignition"] = True
  Params().put("HelioraOnroadBlockers", "accepted_terms", block=True)
  assert not healthcheck.check_parked(10, 2, 2)
  assert "FAIL  onroad start: still offroad because of: accepted_terms" in capsys.readouterr().out


def test_past_interrupts_fail_the_parked_check_but_undo_nothing(device, capsys):
  device.update(ignition=True, started=True, faults=("interruptRateCan2",), interrupts=1500)
  assert healthcheck.check_with_cereal(15) == (True, [])
  assert not healthcheck.check_parked(10, 3, 2)
  out = capsys.readouterr().out
  assert "FAIL  panda: panda[0] faultStatus=faultTemp; panda[0] faults=['interruptRateCan2']" in out
  assert "INFO  CAN bus 1: 1500 and 0 interrupts per second" in out


@pytest.mark.parametrize("detector, result", [
  ((True, ""), "PASS  detector for people and objects\n"),
  ((False, "not calibrated"), "PASS  detector for people and objects\n"),
  ((False, "missing model"), "FAIL  detector for people and objects: not loaded: missing model"),
  (None, "FAIL  detector for people and objects: it sends nothing"),
])
def test_parked_check_says_if_a_detector_that_is_on_has_loaded(device, capsys, detector, result):
  Params().put_bool("HelioraObjectDetector", True, block=True)
  device.update(ignition=True, started=True, detector=detector)
  assert healthcheck.check_parked(10, 3, 1) == result.startswith("PASS")
  out = capsys.readouterr().out
  assert result in out and "INFO  detector for speed bumps: off" in out


@pytest.mark.parametrize("dropped, detector, result", [
  (0.2, None, "PASS  driving model keeps up: 0.2% of the camera frames skipped, with no detector running"),
  (0.2, (True, ""), "PASS  driving model keeps up: 0.2% of the camera frames skipped, with the detector for people and objects running"),
  (30., (True, ""), "FAIL  driving model keeps up: 30.0% of the camera frames skipped, with the detector for people and objects running"),
])
def test_parked_check_says_if_the_driving_model_skips_frames(device, capsys, dropped, detector, result):
  Params().put_bool("HelioraObjectDetector", detector is not None, block=True)
  device.update(ignition=True, started=True, detector=detector, dropped=dropped)
  assert healthcheck.check_parked(10, 3, 1, 1) == result.startswith("PASS")
  assert result in capsys.readouterr().out


def test_other_faults_and_a_busy_bus_still_fail(device):
  device.update(faults=("interruptRateCan2",), interrupts=20000)
  ok, problems = healthcheck.check_with_cereal(3)
  assert not ok and problems == ["panda[0] faultStatus=faultTemp", "panda[0] faults=['interruptRateCan2']"]
  device.update(faults=("interruptRateCan2", "relayMalfunction"), interrupts=1500)
  time.sleep(1)
  ok, problems = healthcheck.check_with_cereal(3)
  assert not ok and problems == ["panda[0] faultStatus=faultTemp", "panda[0] faults=['relayMalfunction']"]


def test_interrupt_limit_matches_the_panda():
  config = Path(__file__).parents[2] / "panda/board/stm32h7/stm32h7_config.h"
  assert f"#define CAN_INTERRUPT_RATE {healthcheck.CAN_INTERRUPT_RATE}U" in config.read_text()


def test_camera_log_has_no_device_details(tmp_path, monkeypatch):
  from openpilot.common.hardware.hw import Paths
  monkeypatch.setattr(Paths, "swaglog_root", staticmethod(lambda: str(tmp_path)))
  entries = [
    {"ctx": {"daemon": "camerad", "dongle_id": "secret"}, "msg$s": "sensor failed"},
    {"ctx": {"daemon": "camerad"}, "msg": "retried"},
    {"ctx": {"daemon": "ui"}, "msg": "not camerad"},
  ]
  (tmp_path / "swaglog.0000000001").write_text("\n".join(json.dumps(e) for e in entries))
  assert healthcheck._camera_log() == ["sensor failed", "retried"]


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
