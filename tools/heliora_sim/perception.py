"""Realistic longitudinal perception model for the Heliora controls simulator.

Perfect mode keeps the previous ground-truth lead latch.
Realistic mode applies class-dependent range, latency, noise, misses,
false positives, and pedestrian occlusion until the actor emerges.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tools.heliora_sim.physics import MODEL_Y_LENGTH_M, EgoState, TrafficActor

# Day / night / haze detection ranges (meters) by class.
RANGE_M = {
  "vehicle": {"day": 110.0, "night": 72.0, "haze": 58.0},
  "pedestrian": {"day": 52.0, "night": 32.0, "haze": 28.0},
  "cyclist": {"day": 60.0, "night": 36.0, "haze": 32.0},
}
LATENCY_S = {
  "vehicle": (0.10, 0.22),
  "pedestrian": (0.16, 0.30),
  "cyclist": (0.14, 0.28),
}
MISS_P = {
  "vehicle": {"day": 0.03, "night": 0.08, "haze": 0.10},
  "pedestrian": {"day": 0.10, "night": 0.22, "haze": 0.24},
  "cyclist": {"day": 0.08, "night": 0.18, "haze": 0.20},
}


def weather_bin(weather: str) -> str:
  w = (weather or "clear").lower()
  if w == "night":
    return "night"
  if w in ("sand_haze", "sandstorm", "desert_fog", "dawn_glare", "sunset_glare", "rain", "wet"):
    return "haze"
  return "day"


def actor_class(act: TrafficActor) -> str:
  kind = getattr(act, "kind", "car")
  if kind == "pedestrian" or act.length_m <= 1.0 or act.width_m <= 0.85:
    return "pedestrian"
  if kind == "cyclist":
    return "cyclist"
  return "vehicle"


def pedestrian_emerged(act: TrafficActor) -> bool:
  """Roadside pedestrians stay occluded until they start crossing into the lane."""
  if actor_class(act) != "pedestrian":
    return True
  prev = getattr(act, "prev_d", None)
  if abs(act.d) < 1.85:
    return True
  if prev is not None and abs(act.d) + 1e-3 < abs(prev) and abs(act.d) < 2.45:
    return True
  return False


@dataclass
class PerceivedLead:
  d_rel: float | None = None
  v_lead: float | None = None
  y_rel: float = 0.0
  kind: str = "car"
  present: bool = False
  tracks: list[dict[str, Any]] = field(default_factory=list)


class RealisticPerception:
  def __init__(self, weather: str = "clear", seed: int = 0, detector_enabled: bool = True):
    self.weather = weather_bin(weather)
    self.rng = np.random.default_rng(seed + 917)
    self.detector_enabled = bool(detector_enabled)
    self._history: deque[tuple[float, list[dict[str, Any]]]] = deque()
    self._false_until = -1.0
    self._false_track: dict[str, Any] | None = None

  def _range_limit(self, cls: str, v_ego: float = 0.0) -> float:
    base = RANGE_M[cls][self.weather]
    if not self.detector_enabled or cls != "vehicle":
      return base
    # Radar/vision fusion has to see a stopped queue before the 140 km/h
    # stopping distance. Stock vision range alone is shorter than that stop.
    stop_m = max(0.0, v_ego) * 0.20 + (max(0.0, v_ego) ** 2) / (2.0 * 3.48) + 45.0
    cap = {"day": 240.0, "night": 180.0, "haze": 150.0}[self.weather]
    return float(min(cap, max(base, stop_m)))

  def _latency(self, cls: str) -> float:
    lo, hi = LATENCY_S[cls]
    # Deterministic mid-band plus a small seeded jitter.
    return float(0.5 * (lo + hi) + self.rng.uniform(-0.02, 0.02))

  def _occluded(self, act: TrafficActor, ego: EgoState, actors: list[TrafficActor]) -> bool:
    ds = act.s - ego.s
    for other in actors:
      if other is act:
        continue
      ods = other.s - ego.s
      if 0.6 < ods < ds - 1.5 and abs(other.d - ego.d) < 1.55 and abs(other.d - act.d) < 1.35:
        return True
    return False

  def observe(self, t: float, ego: EgoState, actors: list[TrafficActor],
              long_safety: bool) -> PerceivedLead:
    raw: list[dict[str, Any]] = []
    for act in actors:
      cls = actor_class(act)
      ds = act.s - ego.s
      if ds <= 0.4:
        continue
      d_rel = ds - (MODEL_Y_LENGTH_M / 2.0 + act.length_m / 2.0)
      y_rel = act.d - ego.d
      reveal_s = getattr(act, "reveal_s", None)
      if reveal_s is not None and ego.s < float(reveal_s):
        continue
      if d_rel > self._range_limit(cls, ego.v):
        continue
      if self.detector_enabled and cls != "pedestrian" and self._occluded(act, ego, actors):
        continue
      if cls == "pedestrian":
        if not self.detector_enabled:
          # Stock supercombo / radarState have no pedestrian class.
          continue
        if not pedestrian_emerged(act):
          continue
      else:
        # Vehicles: stock lead path sees in-path cars; overlay/detector also
        # sees closing cut-ins. Without overlay, keep the late in-path gate.
        in_path = abs(y_rel) < 1.6
        prev = getattr(act, "prev_d", None)
        cutting = prev is not None and abs(act.d) + 1e-4 < abs(prev) and abs(y_rel) < 4.1
        if not in_path and not (long_safety and cutting):
          continue
      miss_p = MISS_P[cls][self.weather]
      if self.rng.random() < miss_p:
        continue
      noise_d = float(self.rng.normal(0.0, 0.25 + 0.012 * max(d_rel, 1.0)))
      noise_v = float(self.rng.normal(0.0, 0.35 + (0.25 if cls == "pedestrian" else 0.15)))
      noise_y = float(self.rng.normal(0.0, 0.12 if cls != "pedestrian" else 0.18))
      raw.append({
        "dRel": max(0.3, d_rel + noise_d),
        "vLead": float(act.v + noise_v),
        "yRel": y_rel + noise_y,
        "class": cls if cls != "vehicle" else "vehicle",
        "prob": float(np.clip(self.rng.normal(0.82, 0.08), 0.45, 0.99)),
        "occluded": False,
        "latency": self._latency(cls),
      })

    # Rare false-positive pedestrian, ignored by the overlay below prob 0.40
    # but occasionally strong enough to cause a brief brake.
    if self.detector_enabled and t > self._false_until and self.rng.random() < 0.004:
      self._false_until = t + 0.35
      self._false_track = {
        "dRel": float(self.rng.uniform(22.0, 38.0)),
        "vLead": 0.0,
        "yRel": float(self.rng.uniform(-1.2, 1.2)),
        "class": "pedestrian",
        "prob": float(self.rng.uniform(0.28, 0.44)),
        "occluded": False,
        "latency": 0.20,
      }
    if self._false_track is not None and t <= self._false_until:
      raw.append(dict(self._false_track))

    self._history.append((t, raw))
    while self._history and t - self._history[0][0] > 0.45:
      self._history.popleft()

    delayed: list[dict[str, Any]] = []
    for ts, snapshot in self._history:
      for item in snapshot:
        if t - ts + 1e-9 >= item["latency"]:
          delayed.append(item)
    # Keep the latest delayed observation of each class/position cluster.
    if not delayed:
      return PerceivedLead(tracks=[])

    # Prefer the most critical delayed track as the controlling lead.
    def key(tr: dict[str, Any]) -> tuple[float, float]:
      return (tr["dRel"], 0.0 if tr["class"] != "vehicle" else 1.0)

    def critical(tr: dict[str, Any]) -> tuple[float, float]:
      closing = float(ego.v) - float(tr["vLead"])
      ttc = float(tr["dRel"]) / closing if closing > 0.25 else 1e6
      return (ttc, float(tr["dRel"]))
    delayed.sort(key=critical if self.detector_enabled else key)
    # Reject unconfirmed pedestrian blips / low-probability false positives.
    confirmed = []
    ped_hits = sum(1 for tr in delayed if tr["class"] == "pedestrian" and tr["prob"] >= 0.55)
    for tr in delayed:
      if tr["class"] == "pedestrian" and (tr["prob"] < 0.55 or ped_hits < 3):
        continue
      confirmed.append(tr)
    if not confirmed:
      return PerceivedLead(tracks=delayed)
    best = confirmed[0]
    kind = "pedestrian" if best["class"] == "pedestrian" else ("cyclist" if best["class"] == "cyclist" else "car")
    return PerceivedLead(
      d_rel=float(best["dRel"]),
      v_lead=float(best["vLead"]),
      y_rel=float(best["yRel"]),
      kind=kind,
      present=True,
      tracks=delayed,
    )
