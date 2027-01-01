"""Hears sirens with Google's YAMNet, unchanged, and decides how the car slows down for them.

YAMNet (Apache-2.0, github.com/tensorflow/models/tree/master/research/audioset/yamnet) scores 521 kinds of sound in one second
of 16 kHz audio, which is what micd records. models/yamnet.onnx is huggingface.co/audiojs/yamnet. It takes the log-mel
picture that log_mel() makes.

One microphone can't tell where a siren is or whether it comes closer. So the car only slows down a little and the driver
decides what to do. It never stops or changes lanes for a sound.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from openpilot.common.constants import CV

SAMPLE_RATE = 16000
SAMPLES = 15600  # of one look, 0.975 s
LOOK_HZ = 2.0
# Emergency vehicle, police car, ambulance and fire engine sirens, siren. Without "civil defense siren"
SIREN_CLASSES = [316, 317, 318, 319, 390]

LOUDNESS = 10 ** (-25 / 20)  # YAMNet misses quiet sounds, so they are made this loud first
MAX_GAIN = 30.0

HEARD_SCORE = 0.3
STILL_SCORE = 0.2
LOOKS = 7
HEARD_LOOKS = 5  # of the last LOOKS, so 2.5 to 3.5 s. Horns and passages in music are shorter
GONE_S = 6.0  # sirens pause, and get drowned by other sounds

SLOW_DOWN = 20 * CV.KPH_TO_MS
MIN_SPEED = 30 * CV.KPH_TO_MS
SIREN_BRAKE = 0.8  # m/s^2
MAX_SLOW_S = 30.0  # music with a siren in it must not hold the car back for long


def _mel_matrix() -> np.ndarray:
  """64 triangles from 125 to 7500 Hz, the same as tf.signal.linear_to_mel_weight_matrix."""
  def mel(hz):
    return 1127.0 * np.log1p(np.asarray(hz) / 700.0)
  bins = mel(np.linspace(0.0, SAMPLE_RATE / 2, 257)[1:])[:, None]
  edges = np.linspace(mel(125.0), mel(7500.0), 66)
  low, center, high = edges[:-2], edges[1:-1], edges[2:]
  weights = np.minimum((bins - low) / (center - low), (high - bins) / (high - center))
  return np.vstack([np.zeros((1, 64)), np.maximum(0.0, weights)])


MEL = _mel_matrix()
WINDOW = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)


def log_mel(sound: np.ndarray) -> np.ndarray:
  """SAMPLES values from -1 to 1 -> YAMNet's input, 96 steps of 10 ms with 64 pitches."""
  gain = np.clip(LOUDNESS / (np.sqrt(np.mean(np.square(sound))) + 1e-9), 1.0, MAX_GAIN)
  frames = np.lib.stride_tricks.sliding_window_view(sound * gain, 400)[::160][:96] * WINDOW
  return np.log(np.abs(np.fft.rfft(frames, 512)) @ MEL + 1e-3).astype(np.float32)[None]


def siren_score(scores: np.ndarray) -> float:
  return float(np.max(scores.reshape(-1)[SIREN_CLASSES]))


class SirenTracker:
  """A siren counts once most of the last few looks heard it, and until it has been quiet for a while."""

  def __init__(self) -> None:
    self.reset()

  def reset(self) -> None:
    self.heard = False
    self._looks: deque[bool] = deque(maxlen=LOOKS)
    self._last_t = 0.0

  def update(self, score: float, t: float) -> bool:
    self._looks.append(score > HEARD_SCORE)
    if sum(self._looks) >= HEARD_LOOKS:
      self.heard = True
    if score > STILL_SCORE:
      self._last_t = t
    elif t - self._last_t > GONE_S:
      self.heard = False
    return self.heard


class SirenSlowdown:
  """The speed cap for a siren: 20 km/h less than when it was first heard, for half a minute at most."""

  def __init__(self) -> None:
    self._since: float | None = None
    self._cap = float("inf")

  def update(self, heard: bool, v_ego: float, gas_pressed: bool, t: float) -> float:
    if not heard:
      self._since, self._cap = None, float("inf")
      return self._cap
    if self._since is None:
      self._since = t
      self._cap = max(MIN_SPEED, v_ego - SLOW_DOWN)
    if gas_pressed or t - self._since > MAX_SLOW_S:
      self._cap = float("inf")  # until this siren is gone. The driver knows better, or it is taking too long
    return self._cap
