"""Brake for people, cyclists and vehicles that are crossing our path, before they are in it.

Works from helioraObjectTracks, so it only acts while the object detector option is on. Each track's movement across our
path is measured, and it counts when it will be in our way around the time that we get there.
"""
from dataclasses import dataclass

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.lead_check import Lead

MIN_PROB = 0.55  # same as the longitudinal safety overlay
IN_WAY_M = 1.6  # m from our path to the middle of a person: half the car and a bit of room
BEFORE_T = 1.0  # s, still in the way if they leave our path this long before we arrive
AFTER_T = 1.5  # s, or step into it this long after
MIN_LAT_V = 0.5  # m/s, slower is noise or somebody waiting
VEHICLE_MIN_LAT_V = 2.0  # m/s, faster than a lane change
VEHICLE_MAX_LONG_V = 3.0  # m/s, a crossing vehicle hardly moves along our road
MIN_AGE_T = 0.25  # s
MAX_GONE_T = 0.3  # s
MAX_RANGE_T = 6.0  # s
Y_GAIN, VY_GAIN = 0.25, 0.04  # alpha-beta filter at 20 Hz


@dataclass
class _Crosser:
  y: float  # m from our path
  vy: float = 0.0
  age: float = 0.0
  gone: float = 0.0


class CrossingUsers:
  def __init__(self, dt=DT_MDL):
    self.dt = dt
    self.seen: dict[int, _Crosser] = {}

  def reset(self):
    self.seen = {}

  def _track(self, track_id: int, y: float) -> _Crosser:
    c = self.seen.setdefault(track_id, _Crosser(y))
    dt = self.dt + c.gone
    y_pred = c.y + c.vy * dt
    c.y = y_pred + Y_GAIN * (y - y_pred)
    c.vy += VY_GAIN * (y - y_pred) / self.dt
    c.age += dt
    c.gone = 0.0
    return c

  @staticmethod
  def _in_way(c: _Crosser, t_arrive: float, min_lat_v: float) -> bool:
    if abs(c.y) < IN_WAY_M and abs(c.vy) < MIN_LAT_V:
      return True
    if abs(c.vy) < min_lat_v:
      return False
    enter, leave = sorted(((-IN_WAY_M - c.y) / c.vy, (IN_WAY_M - c.y) / c.vy))
    return leave > max(0.0, t_arrive - BEFORE_T) and enter < t_arrive + AFTER_T

  def update(self, object_tracks, v_ego: float, path_x, path_y) -> list[Lead]:
    """Everyone who will be in our way, as stopped leads."""
    out: list[Lead] = []
    found = set()
    for tr in object_tracks.tracks if object_tracks is not None and object_tracks.available else []:
      if tr.prob < MIN_PROB or tr.occluded or tr.dRel <= 0.4:
        continue
      cls = str(getattr(tr, "class"))
      person = cls in ("pedestrian", "cyclist")
      if not person and cls != "vehicle":
        continue
      # yRel is positive to the left, the model's path to the right
      y = tr.yRel + (float(np.interp(tr.dRel, path_x, path_y)) if len(path_x) and len(path_x) == len(path_y) else 0.0)
      found.add(tr.trackId)
      c = self._track(tr.trackId, y)
      t_arrive = tr.dRel / max(v_ego, 1.0)
      if c.age < MIN_AGE_T or t_arrive > MAX_RANGE_T:
        continue
      if person:
        # Somebody who moves along with us is not crossing: keep their speed.
        if self._in_way(c, t_arrive, MIN_LAT_V):
          out.append(Lead(tr.dRel, max(0.0, tr.vLead), 0.0))
      elif tr.vLead < VEHICLE_MAX_LONG_V and abs(c.vy) > VEHICLE_MIN_LAT_V and self._in_way(c, t_arrive, VEHICLE_MIN_LAT_V):
        out.append(Lead(tr.dRel, 0.0, 0.0))
    for track_id in list(self.seen):
      if track_id not in found:
        self.seen[track_id].gone += self.dt
        if self.seen[track_id].gone > MAX_GONE_T:
          del self.seen[track_id]
    return out
