#!/usr/bin/env python3
"""Listens for sirens twice a second and publishes helioraSiren.

The sound comes from micd and stays in the memory of this process, one second at a time. It is never written to a file,
logged or sent. Without the model it stays alive and reports available=false.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from openpilot.cereal import messaging
from openpilot.common.realtime import config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.heliora import vision_runtime
from openpilot.selfdrive.heliora.siren import LOOK_HZ, SAMPLE_RATE, SAMPLES, SirenTracker, log_mel, siren_score

NO_SOUND_S = 2.0


class Listener:
  """The last second of sound, and what the model makes of it."""

  def __init__(self, net: Any):
    self.net = net
    self.tracker = SirenTracker()
    self.sound = np.zeros(0, np.float32)
    self.last_sound_t = -1e9
    self._last_report_t = -1e9

  def add(self, data: bytes, t: float) -> None:
    new = np.frombuffer(data, np.int16).astype(np.float32) / 32768.0
    self.sound = np.concatenate((self.sound, new))[-SAMPLES:]
    self.last_sound_t = t

  def look(self, t: float) -> Any | None:
    """A message when there is something new to say."""
    if t - self.last_sound_t > NO_SOUND_S:
      self.sound = self.sound[:0]
      return self._unavailable("no sound from the microphone", t)
    due = self.net.due()
    if self.net.paused_for:
      return self._unavailable(f"paused: {self.net.paused_for}", t)
    if not due or len(self.sound) < SAMPLES:
      return None
    start = time.monotonic()
    score = siren_score(self.net.run(None, {self.net.input_name: log_mel(self.sound)})[0])
    return make_message(self.tracker.update(score, t), score, inference_ms=(time.monotonic() - start) * 1e3)

  def _unavailable(self, reason: str, t: float) -> Any | None:
    self.tracker.reset()
    if t - self._last_report_t < 1.0 / LOOK_HZ:
      return None
    self._last_report_t = t
    return make_message(False, reason=reason)


def make_message(heard: bool, score: float = 0.0, reason: str = "", inference_ms: float = 0.0) -> Any:
  msg = messaging.new_message("helioraSiren", valid=not reason)
  out = msg.helioraSiren
  out.available = not reason
  out.fallbackReason = reason
  out.heard = heard
  out.score = score
  out.inferenceMs = inference_ms
  return msg


def main() -> None:
  config_realtime_process(5, 5)
  pm = messaging.PubMaster(["helioraSiren"])
  try:
    listener = Listener(vision_runtime.load("yamnet", hz=LOOK_HZ))
  except Exception as e:
    cloudlog.exception("sirens: no model")
    while True:
      pm.send("helioraSiren", make_message(False, reason=str(e)))
      time.sleep(1.0 / LOOK_HZ)

  sock = messaging.sub_sock("rawAudioData", timeout=100)
  while True:
    for msg in messaging.drain_sock(sock, wait_for_one=True):
      if msg.rawAudioData.sampleRate == SAMPLE_RATE:
        listener.add(msg.rawAudioData.data, time.monotonic())
    try:
      report = listener.look(time.monotonic())
    except Exception as e:  # a process that stops would disengage openpilot
      cloudlog.exception("sirens: look failed")
      report = make_message(False, reason=str(e))
      time.sleep(1.0 / LOOK_HZ)
    if report is not None:
      pm.send("helioraSiren", report)


if __name__ == "__main__":
  main()
