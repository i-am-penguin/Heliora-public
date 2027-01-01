"""Runs Heliora's detectors on the comma's CPU, next to the driving software and never in its way.

The GPU has no room for them. On recorded comma four drives the driving model takes 29 ms and driver monitoring 16 ms of
every 50 ms, and the two wait for each other when they overlap.

  net = load("heliora_speed_bumps", hz=4.0)  # openpilot/selfdrive/heliora/models/heliora_speed_bumps.onnx
  if net.due():                              # at most hz times a second, less often when there is no time
    out = net.run(None, {net.input_name: image})

 - They run at normal priority on the cores 5 and 6. The planner, the cameras and the screen are realtime processes, so they always go first.
 - Every network is timed. All of them together get SHARE of one core. When they need more, they look less often.
 - The one that sees people (FIRST) comes before the others, because every look it misses is a later brake. It gets up to FIRST_SHARE and
   never waits. The others share what it leaves, and one of them runs at a time, in every process together.
 - When the driving model drops frames, or the plan comes late, all of them stop at once and come back slowly.
 - status() has the measured times, for the parked check.
"""
from __future__ import annotations

import fcntl
import importlib
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from openpilot.common.hardware import PC
from openpilot.common.swaglog import cloudlog

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
BUNDLED = HERE.parents[2] / "third_party" / "onnxruntime_comma"
SHARED = Path("/dev/shm/heliora_vision")

CORES = [5, 6]
SHARE = 0.8  # of one core, for all networks together. On recorded drives core 5 was 65% busy and core 6 12%
FIRST = "heliora_objects"
FIRST_SHARE = 0.55
NICE = 10  # of the others
STALE_S = 5.0  # a network that has not run for this long does not count
LOG_EVERY_S = 60.0

MAX_FRAME_DROP_PERC = 1.0  # modelV2.frameDropPerc
MAX_PLAN_DELAY_S = 0.03  # from the driving model's output to the plan. 8 ms on recorded drives, 16 at most
PAUSE_S = 5.0  # doubles every time, up to MAX_PAUSE_S
MAX_PAUSE_S = 80.0
CALM_S = 60.0  # after this long without trouble the next pause is short again


def _onnxruntime() -> Any:
  try:
    return importlib.import_module("onnxruntime")
  except ImportError:
    if str(BUNDLED) not in sys.path:
      sys.path.append(str(BUNDLED))
    return importlib.import_module("onnxruntime")


def available() -> bool:
  try:
    _onnxruntime()
    return True
  except ImportError:
    return False


class DrivingWatch:
  """Whether the driving model and the planner keep up."""

  def __init__(self, sm: Any = None):
    if sm is None:
      from openpilot.cereal import messaging
      sm = messaging.SubMaster(["modelV2", "longitudinalPlan", "deviceState"])
    self.sm = sm

  def trouble(self) -> str:
    self.sm.update(0)
    if self.sm.updated["modelV2"] and self.sm["modelV2"].frameDropPerc > MAX_FRAME_DROP_PERC:
      return "the driving model drops frames"
    if self.sm.updated["longitudinalPlan"] and \
       (self.sm.logMonoTime["longitudinalPlan"] - self.sm["longitudinalPlan"].modelMonoTime) * 1e-9 > MAX_PLAN_DELAY_S:
      return "the plan is late"
    if self.sm.seen["deviceState"] and str(self.sm["deviceState"].thermalStatus) in ("red", "danger"):
      return "the comma is hot"
    return ""


class Net:
  def __init__(self, session: Any, name: str, hz: float, watch: DrivingWatch | None, clock: Callable[[], float] = time.monotonic,
               shared: Path = SHARED):
    self.session, self.name, self.hz, self.watch, self.clock, self.shared = session, name, hz, watch, clock, shared
    self.input_name: str = session.get_inputs()[0].name
    self.ms = 0.0  # one look, smoothed
    self.worst_ms = 0.0
    self.paused_for = ""
    self.runs = self.pauses = 0
    self._busy_s = 0.0
    self._last_run = self._next_run = self._pause_until = self._last_trouble = -1e9
    self._pause_s = PAUSE_S
    self._interval = 1.0 / hz
    self._started = self._last_log = clock()
    shared.mkdir(parents=True, exist_ok=True)
    self._lock = open(shared / "lock", "a")
    self._stats = shared / f"{name}.json"

  def get_inputs(self) -> Any:
    return self.session.get_inputs()

  def due(self) -> bool:
    now = self.clock()
    if self.watch is not None and (trouble := self.watch.trouble()):
      if now >= self._pause_until:  # otherwise it is the pause that already runs
        self._pause_s = min(2 * self._pause_s, MAX_PAUSE_S) if now - self._last_trouble < CALM_S + self._pause_s else PAUSE_S
        self._pause_until = now + self._pause_s
        self.pauses += 1
        self.paused_for = trouble
        cloudlog.warning(f"heliora vision: {self.name} pauses for {self._pause_s:.0f} s, {trouble}")
        self._write(now)
      self._last_trouble = now
    if now < self._pause_until:
      return False
    self.paused_for = ""
    return now >= self._next_run

  def run(self, names: list[str] | None, inputs: dict[str, np.ndarray]) -> list[Any]:
    start = self.clock()
    # Looks are counted from the last start, so that a slow one does not shift the next one
    self._next_run = max(self._next_run + self._interval, start + 0.5 * self._interval)
    if self.name != FIRST:
      fcntl.flock(self._lock, fcntl.LOCK_EX)
    try:
      begin = self.clock()
      out = self.session.run(names, inputs)
      now = self.clock()
    finally:
      fcntl.flock(self._lock, fcntl.LOCK_UN)
    took = (now - begin) * 1e3
    self.ms = took if not self.runs else 0.9 * self.ms + 0.1 * took
    self.worst_ms = max(self.worst_ms, took)
    self.runs += 1
    self._busy_s += took * 1e-3
    self._last_run = now
    self._write(now)
    self._interval = self._pace(now) / self.hz
    if now - self._last_log > LOG_EVERY_S:
      self._last_log = now
      cloudlog.event("heliora_vision", net=self.name, ms=round(self.ms, 1), worst_ms=round(self.worst_ms, 1),
                     hz=round(1.0 / self._interval, 2), runs=self.runs, pauses=self.pauses)
    return out

  def _write(self, now: float) -> None:
    new = self._stats.with_suffix(f".{os.getpid()}")
    new.write_text(json.dumps({"net": self.name, "ms": round(self.ms, 2), "worst_ms": round(self.worst_ms, 2), "wanted_hz": self.hz,
                               "hz": round(1.0 / self._interval, 2), "runs": self.runs, "pauses": self.pauses,
                               "paused_for": self.paused_for, "t": now}))
    new.replace(self._stats)

  def _pace(self, now: float) -> float:
    """How many times longer than wanted to wait between looks. The same for every network but the first."""
    loads = {s["net"]: s["ms"] * 1e-3 * s["wanted_hz"] for s in status(self.shared) if now - s["t"] < STALE_S}
    first = loads.pop(FIRST, 0.0)
    if self.name == FIRST:
      return max(1.0, first / FIRST_SHARE)
    return max(1.0, sum(loads.values()) / (SHARE - min(first, FIRST_SHARE)))


def status(shared: Path = SHARED) -> list[dict[str, Any]]:
  """The last numbers of each network since the comma started: ms per look, looks per second, pauses and why it pauses now."""
  found = []
  for path in sorted(shared.glob("*.json")):
    try:
      found.append(json.loads(path.read_text()))
    except (OSError, ValueError):
      continue
  return found


def load(model: str | Path, hz: float, watch: bool = True) -> Net:
  """model: a name in models/, or a path. Raises when the model or onnxruntime is missing.

  This lowers the priority of the calling process to normal. Call it after config_realtime_process.
  """
  path = model if isinstance(model, Path) else MODELS / f"{model}.onnx"
  if not path.is_file():
    raise FileNotFoundError(f"missing model {path.name}")
  ort = _onnxruntime()
  options = ort.SessionOptions()
  options.intra_op_num_threads = options.inter_op_num_threads = 1
  options.log_severity_level = 3
  if not PC:
    os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
    os.sched_setaffinity(0, CORES)
    if path.stem != FIRST:
      os.setpriority(os.PRIO_PROCESS, 0, NICE)
  session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
  return Net(session, path.stem, hz, DrivingWatch() if watch and not PC else None)
