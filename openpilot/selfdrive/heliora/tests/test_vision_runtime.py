"""The detectors must stay inside their share of the processor and stop when the driving software needs it."""
import ast
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.heliora import vision_runtime
from openpilot.selfdrive.heliora.vision_runtime import FIRST, FIRST_SHARE, MAX_PAUSE_S, PAUSE_S, SHARE, DrivingWatch, Net, status


class Clock:
  t = 100.0

  def __call__(self) -> float:
    return self.t


class Session:
  def __init__(self, clock, ms):
    self.clock, self.ms = clock, ms

  def get_inputs(self):
    return [SimpleNamespace(name="images")]

  def run(self, _names, _inputs):
    self.clock.t += self.ms * 1e-3
    return [np.zeros(1)]


class Watch(DrivingWatch):
  reason = ""

  def __init__(self):
    super().__init__(sm=object())

  def trouble(self):
    return self.reason


def drive(clock, nets, seconds, step=0.01):
  end = clock.t + seconds
  runs = dict.fromkeys(nets, 0)
  while clock.t < end:
    for net in nets:
      if net.due():
        net.run(None, {})
        runs[net] += 1
    clock.t += step
  return [n / seconds for n in runs.values()]


def test_looks_as_often_as_wanted_when_there_is_time(tmp_path):
  clock = Clock()
  net = Net(Session(clock, 40), "a", 5.0, Watch(), clock, tmp_path)
  rate, = drive(clock, [net], 60)
  assert rate == pytest.approx(5.0, rel=0.05)


def test_all_networks_together_stay_inside_the_share(tmp_path):
  clock = Clock()
  nets = [Net(Session(clock, ms), name, hz, Watch(), clock, tmp_path) for name, ms, hz in (("a", 150, 5.0), ("b", 100, 4.0), ("c", 200, 2.0))]
  rates = drive(clock, nets, 60)
  busy = sum(r * ms * 1e-3 for r, ms in zip(rates, (150, 100, 200), strict=True))
  assert busy <= SHARE * 1.05
  assert busy > SHARE * 0.8
  assert rates[0] / rates[2] == pytest.approx(2.5, rel=0.15)  # each gives up the same part


def test_the_one_that_sees_people_goes_first(tmp_path):
  clock = Clock()
  nets = [Net(Session(clock, ms), name, hz, Watch(), clock, tmp_path) for name, ms, hz in ((FIRST, 50, 10.0), ("b", 50, 4.0), ("c", 100, 2.0))]
  first, *others = drive(clock, nets, 60)
  assert first > 8.5
  assert others[0] < 3.5 and others[1] < 1.8
  assert sum(r * ms * 1e-3 for r, ms in zip((first, *others), (50, 50, 100), strict=True)) <= SHARE * 1.05
  clock = Clock()
  slow = Net(Session(clock, 200), FIRST, 10.0, Watch(), clock, tmp_path / "slow")
  rate, = drive(clock, [slow], 60)
  assert rate * 0.2 <= FIRST_SHARE * 1.05


def test_stops_at_once_and_waits_longer_each_time(tmp_path):
  clock, watch = Clock(), Watch()
  net = Net(Session(clock, 40), "a", 5.0, watch, clock, tmp_path)
  pauses = []
  for _ in range(6):
    drive(clock, [net], 2)
    watch.reason = "the driving model drops frames"
    assert not net.due() and net.paused_for and status(tmp_path)[0]["paused_for"]
    watch.reason = ""
    start = clock.t
    while not net.due():
      clock.t += 0.05
    pauses.append(clock.t - start)
  assert pauses == pytest.approx([PAUSE_S, 10, 20, 40, MAX_PAUSE_S, MAX_PAUSE_S], abs=0.2)
  drive(clock, [net], 200)
  watch.reason = "the plan is late"
  net.due()
  watch.reason = ""
  assert net._pause_s == PAUSE_S
  assert net.pauses == 7


@pytest.mark.parametrize("drop, delay, thermal, stops", [(0.0, 0.01, "green", False), (5.0, 0.01, "green", True),
                                                          (0.0, 0.2, "green", True), (0.0, 0.01, "red", True)])
def test_watch(drop, delay, thermal, stops):
  values = {"modelV2": SimpleNamespace(frameDropPerc=drop), "longitudinalPlan": SimpleNamespace(modelMonoTime=10**9),
            "deviceState": SimpleNamespace(thermalStatus=thermal)}

  class SM:
    updated = seen = dict.fromkeys(values, True)
    logMonoTime = {"longitudinalPlan": int((1.0 + delay) * 1e9)}

    def update(self, _timeout):
      pass

    def __getitem__(self, name):
      return values[name]

  sm = SM()
  assert bool(DrivingWatch(sm).trouble()) == stops


def test_one_network_at_a_time(tmp_path):
  inside, most = [0], [0]
  gate = threading.Lock()

  class Slow(Session):
    def run(self, _names, _inputs):
      with gate:
        inside[0] += 1
        most[0] = max(most[0], inside[0])
      threading.Event().wait(0.01)
      with gate:
        inside[0] -= 1
      return []

  nets = [Net(Slow(None, 0), f"n{i}", 5.0, None, shared=tmp_path) for i in range(3)]
  threads = [threading.Thread(target=lambda n=n: [n.run(None, {}) for _ in range(5)]) for n in nets]
  for t in threads:
    t.start()
  for t in threads:
    t.join()
  assert most[0] == 1
  assert {s["net"]: s["runs"] for s in status(tmp_path)} == {"n0": 5, "n1": 5, "n2": 5}


def test_missing_model():
  with pytest.raises(FileNotFoundError):
    vision_runtime.load("no_such_model", 1.0)


def test_loads_every_model():
  pytest.importorskip("onnxruntime")
  for path in vision_runtime.MODELS.glob("*.onnx"):
    net = vision_runtime.load(path, 1.0)
    shape = [d if isinstance(d, int) else 1 for d in net.get_inputs()[0].shape]
    assert net.run(None, {net.input_name: np.zeros(shape, np.float32)})
    assert net.ms > 0


def test_bundle_is_complete():
  """Every module that the bundled onnxruntime imports when it starts is in the bundle"""
  package = vision_runtime.BUNDLED / "onnxruntime"
  assert len(list((package / "capi").glob("onnxruntime_pybind11_state.cpython-312-aarch64-linux-gnu.so"))) == 1
  for path in package.rglob("*.py"):
    tree = ast.parse(path.read_text())
    for node in tree.body:
      if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("onnxruntime."):
        assert Path(package.parent, *node.module.split(".")).with_suffix(".py").exists() or Path(package.parent, *node.module.split(".")).is_dir(), node.module
