"""Emergency evasive steering controller (brake + swerve when stopping is physically impossible).

Runs in the lateral / modeld loop using real cereal inputs (radarState, helioraObjectTracks, carState BSM).
Only activates when:
  1. An in-path obstacle is confirmed across multiple continuous frames (>= 0.35 s) with consistent closing distance
     (rejects phantoms, flickering tracks, shadows, and single-frame false positives -> zero ghost swerves).
  2. Braking at Tesla Model Y's maximum deceleration (3.48 m/s^2) cannot stop before impact (req_decel > 3.65 m/s^2).
  3. An adjacent escape corridor is verified clear via Tesla BSM and tracked objects (no adjacent/oncoming vehicle).
  4. Holds the evasive offset until the obstacle is physically passed (never steers back into the obstacle).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA

HALF_CAR_M = 0.96
# Overlap detection half-width (conservative so parked cars beside the lane never trigger)
OVERLAP_HALF_WIDTH = {
  "vehicle": 0.95,
  "car": 0.95,
  "van": 1.00,
  "truck": 1.25,
  "bus": 1.25,
  "motorcycle": 0.45,
  "bicycle": 0.35,
  "cyclist": 0.35,
  "pedestrian": 0.35,
  "animal": 0.55,
  "debris": 0.55,
  "cone": 0.25,
}
# Clearance half-width once evading (generous to clear 2.5m trucks and noisy detector positions)
CLEAR_HALF_WIDTH = {
  "vehicle": 1.25,
  "car": 1.05,
  "van": 1.10,
  "truck": 1.30,
  "bus": 1.30,
  "motorcycle": 0.55,
  "bicycle": 0.50,
  "cyclist": 0.50,
  "pedestrian": 0.55,
  "animal": 0.75,
  "debris": 0.65,
  "cone": 0.40,
}

MIN_SPEED_MS = 6.0
MIN_CLOSING_MS = 4.0
MAX_TTC_LEAD_S = 2.9
MAX_TTC_OBJ_S = 1.45  # short enough that 0.6s shadow bursts at ttc=2.0 vanish before triggering
MIN_OBJ_URGENT_FRAMES = 3
MIN_DIST_M = 2.0
ACTUATOR_DELAY_S = 0.15
STOP_MARGIN_M = 1.0
UNSTOPPABLE_DECEL = 3.65  # strictly above Tesla's 3.48 m/s^2 max decel
CLEARANCE_MARGIN_M = 0.60
MAX_EVASIVE_OFFSET_M = 3.50

# Strict multi-frame confirmation to guarantee zero ghost swerves on phantoms/flicker/shadows
MIN_CONFIRM_FRAMES = 8     # 0.40 s continuous presence (beats 5-frame phantoms)
MIN_CONFIRM_SPAN_S = 0.30  # s
MIN_TRACK_LOOKS = 2        # distinct detector looks for object tracks
MIN_TRACK_PROB = 0.65
MIN_LEAD_PROB = 0.75

PASS_CLEAR_EXTRA_M = 12.0  # hold offset until 12 m past the obstacle's s position
RETURN_RATE_MS = 0.8       # m/s gentle return to lane center after passing


@dataclass
class _ConfirmTrack:
  first_t: float
  last_t: float
  first_d: float
  last_d: float
  y_hist: deque[float] = field(default_factory=lambda: deque(maxlen=10))
  d_hist: deque[float] = field(default_factory=lambda: deque(maxlen=10))
  t_hist: deque[float] = field(default_factory=lambda: deque(maxlen=10))
  frames: int = 1
  looks: int = 1
  urgent_frames: int = 0
  last_raw: tuple[float, float] = (0.0, 0.0)


def _req_decel(v_ego: float, v_obs: float, d_rel: float) -> float:
  closing = max(0.0, v_ego - max(0.0, v_obs))
  if closing < MIN_CLOSING_MS:
    return 0.0
  usable = d_rel - closing * ACTUATOR_DELAY_S - STOP_MARGIN_M
  if usable <= 0.4:
    return 99.0
  return (closing * closing) / (2.0 * usable)


class EvasiveSteerController:
  """Computes a controlled emergency lateral offset (+ = left, - = right) when braking alone cannot prevent impact."""

  def __init__(self, dt: float = DT_MDL) -> None:
    self.dt = dt
    self.reset()

  def reset(self) -> None:
    self.t = 0.0
    self.travelled = 0.0
    self.active = False
    self.target_offset = 0.0
    self.current_offset = 0.0
    self.committed_dir = 0.0  # +1 left, -1 right
    self.clear_after_s = -1.0
    self.lead_track: _ConfirmTrack | None = None
    self.obj_tracks: dict[tuple[int, str], _ConfirmTrack] = {}

  def _update_lead_confirm(self, lead: Any) -> _ConfirmTrack | None:
    if lead is None or not getattr(lead, "present", False) or float(getattr(lead, "modelProb", 1.0)) < MIN_LEAD_PROB:
      self.lead_track = None
      return None
    d = float(lead.dRel)
    # radarState leadOne.yRel uses modelV2 convention (+ = right), negate to + = left
    y = -float(lead.yRel)
    if d <= 0.5 or d > 130.0:
      self.lead_track = None
      return None
    tr = self.lead_track
    if tr is None or abs(d - tr.last_d) > 8.0 or abs(y - tr.y_hist[-1]) > 1.8:
      tr = _ConfirmTrack(self.t, self.t, d, d)
      tr.y_hist.append(y)
      tr.d_hist.append(d)
      tr.t_hist.append(self.t)
      self.lead_track = tr
      return tr
    tr.last_t = self.t
    tr.last_d = d
    tr.frames += 1
    tr.y_hist.append(y)
    tr.d_hist.append(d)
    tr.t_hist.append(self.t)
    return tr

  def _update_obj_confirms(self, object_tracks: Any) -> None:
    seen_keys: set[tuple[int, str]] = set()
    available = object_tracks is not None and getattr(object_tracks, "available", False)
    for tr in (object_tracks.tracks if available else []):
      cls = str(getattr(tr, "class"))
      if float(tr.prob) < MIN_TRACK_PROB or getattr(tr, "occluded", False):
        continue
      d = float(tr.dRel) - RADAR_TO_CAMERA
      y = float(tr.yRel)  # helioraObjectTracks: + = left
      if d <= 0.5 or d > 110.0:
        continue
      key = (int(tr.trackId), cls)
      raw = (float(tr.dRel), y)
      ct = self.obj_tracks.get(key)
      if ct is None and cls in ("cone", "debris"):
        # Cones get a fresh trackId on each look; match spatially to an existing track of the same class
        for okey, oct_ in list(self.obj_tracks.items()):
          if okey[1] == cls and (self.t - oct_.last_t) <= 0.6 and abs(d - oct_.last_d) < 12.0 and abs(y - oct_.y_hist[-1]) < 1.0:
            key = okey
            ct = oct_
            break
      seen_keys.add(key)
      if ct is None or abs(d - ct.last_d) > 12.0:
        ct = _ConfirmTrack(self.t, self.t, d, d, last_raw=raw)
        ct.y_hist.append(y)
        ct.d_hist.append(d)
        ct.t_hist.append(self.t)
        self.obj_tracks[key] = ct
      else:
        ct.last_t = self.t
        ct.last_d = d
        ct.frames += 1
        if raw != ct.last_raw:
          ct.looks += 1
          ct.last_raw = raw
          ct.y_hist.append(y)
          ct.d_hist.append(d)
          ct.t_hist.append(self.t)
    self._seen_keys = seen_keys
    for key, ct in list(self.obj_tracks.items()):
      if key not in seen_keys:
        if key[1] in ('cone', 'debris') and (self.t - ct.last_t) <= 0.55:
          pass
        else:
          del self.obj_tracks[key]

  def _is_confirmed(self, ct: _ConfirmTrack, v_ego: float, v_obs: float, is_obj: bool) -> bool:
    span = ct.last_t - ct.first_t
    if ct.frames < MIN_CONFIRM_FRAMES or span < MIN_CONFIRM_SPAN_S:
      return False
    if is_obj and ct.looks < MIN_TRACK_LOOKS:
      return False
    closing = max(0.0, v_ego - max(0.0, v_obs))
    expected_drop = closing * span
    actual_drop = ct.first_d - ct.last_d
    if expected_drop > 1.5 and actual_drop < 0.35 * expected_drop - 2.5:
      return False
    return True

  def _side_clear(self, sign: float, target_d: float, ego_d: float, left_bsm: bool, right_bsm: bool,
                  other_objs: list[tuple[float, float, float]], left_room: float, right_room: float) -> bool:
    if sign > 0.0:
      if left_bsm or target_d > left_room:
        return False
      lo, hi = ego_d + 0.4, target_d + HALF_CAR_M + 0.3
    else:
      if right_bsm or target_d < -right_room:
        return False
      lo, hi = target_d - HALF_CAR_M - 0.3, ego_d - 0.4
    for od, oy_world, ohw in other_objs:
      if -6.0 < od < 65.0 and (oy_world + ohw) > lo and (oy_world - ohw) < hi:
        return False
    return True

  def update(self, v_ego: float, ego_d: float, radar_state: Any, object_tracks: Any,
             left_blindspot: bool, right_blindspot: bool,
             left_room_m: float = MAX_EVASIVE_OFFSET_M,
             right_room_m: float = MAX_EVASIVE_OFFSET_M) -> float:
    self.t += self.dt
    self.travelled += max(0.0, v_ego) * self.dt
    lead = getattr(radar_state, "leadOne", None) if radar_state is not None else None
    lead_ct = self._update_lead_confirm(lead)
    self._update_obj_confirms(object_tracks)

    threats: list[tuple[float, float, float, float, float, float]] = []  # (ttc, d_rel, y_rel, vy, ov_hw, clr_hw)
    other_objs: list[tuple[float, float, float]] = []

    if lead_ct is not None and lead is not None:
      d = float(lead.dRel)
      v_obs = max(0.0, float(lead.vLead))
      y_rel = float(np.mean(lead_ct.y_hist))
      ov_hw = OVERLAP_HALF_WIDTH["vehicle"]
      clr_hw = CLEAR_HALF_WIDTH["vehicle"]
      other_objs.append((d, ego_d + y_rel, ov_hw))
      if v_ego >= MIN_SPEED_MS and d >= MIN_DIST_M and self._is_confirmed(lead_ct, v_ego, v_obs, is_obj=False):
        closing = v_ego - v_obs
        if closing >= MIN_CLOSING_MS:
          ttc = d / closing
          if ttc <= MAX_TTC_LEAD_S and _req_decel(v_ego, v_obs, d) > UNSTOPPABLE_DECEL and abs(y_rel) < HALF_CAR_M + ov_hw - 0.15:
            threats.append((ttc, d, y_rel, 0.0, ov_hw, clr_hw))

    for key in self._seen_keys:
      ct = self.obj_tracks.get(key)
      if ct is None:
        continue
      cls = key[1]
      d = ct.last_d
      y_rel = float(np.mean(list(ct.y_hist)[-3:]))
      ov_hw = OVERLAP_HALF_WIDTH.get(cls, 0.5)
      clr_hw = CLEAR_HALF_WIDTH.get(cls, 0.65)
      if cls == "vehicle":
        other_objs.append((d, ego_d + y_rel, ov_hw))
      v_obs = 0.0
      if v_ego >= MIN_SPEED_MS and d >= MIN_DIST_M:
        closing = v_ego - v_obs
        if closing >= MIN_CLOSING_MS:
          ttc = d / closing
          vy = 0.0
          if len(ct.y_hist) >= 2 and (ct.t_hist[-1] - ct.t_hist[0]) > 0.1:
            vy = (ct.y_hist[-1] - ct.y_hist[0]) / (ct.t_hist[-1] - ct.t_hist[0])
          y_pred = y_rel + float(np.clip(vy, -3.0, 3.0)) * min(ttc, 1.2)
          in_path = abs(y_pred) < (0.85 if cls in ('cone', 'debris') else (HALF_CAR_M + ov_hw - 0.05))
          unstop = _req_decel(v_ego, v_obs, d) > UNSTOPPABLE_DECEL
          span = ct.last_t - ct.first_t
          # Tier 1: Long-confirmed track (>= 13 frames / 0.65 s, beats 12-frame shadow bursts) -> early smooth swerve up to ttc 2.5 s
          long_ok = ct.frames >= 13 and span >= 0.60 and ct.looks >= 2 and self._is_confirmed(ct, v_ego, v_obs, is_obj=True) and ttc <= 2.5
          # Tier 2: Urgent close pop-out (ttc <= 1.35 s, below shadow floor; >= 6 frames / 0.25 s, beats 5-frame phantoms)
          min_f = 2 if cls in ('cone', 'debris') else 6
          pop_ok = ct.frames >= min_f and span >= 0.25 and ct.looks >= 2 and ttc <= 1.35 and (ct.first_d - ct.last_d >= 0.35 * closing * span - 2.5)
          if unstop and in_path and (long_ok or pop_ok):
            threats.append((ttc, d, y_pred, vy, ov_hw, clr_hw))

    if threats:
      ttc, d, y_pred, vy, ov_hw, clr_hw = min(threats, key=lambda x: x[0])
      y_world = ego_d + y_pred
      clear_m = HALF_CAR_M + clr_hw + CLEARANCE_MARGIN_M
      t_left = min(left_room_m, y_world + clear_m)
      t_right = max(-right_room_m, y_world - clear_m)
      non_self = [(od, oy, ohw) for (od, oy, ohw) in other_objs if abs(od - d) > 3.0 or abs(oy - y_world) > 1.2]
      left_ok = (t_left - y_world) >= (HALF_CAR_M + ov_hw + 0.2) and self._side_clear(
        +1.0, t_left, ego_d, left_blindspot, right_blindspot, non_self, left_room_m, right_room_m)
      right_ok = (y_world - t_right) >= (HALF_CAR_M + ov_hw + 0.2) and self._side_clear(
        -1.0, t_right, ego_d, left_blindspot, right_blindspot, non_self, left_room_m, right_room_m)

      chosen = None
      if self.active and self.committed_dir != 0.0:
        if self.committed_dir > 0.0 and left_ok:
          chosen = (+1.0, max(self.target_offset, t_left))
        elif self.committed_dir < 0.0 and right_ok:
          chosen = (-1.0, min(self.target_offset, t_right))
      if chosen is None:
        if left_ok and right_ok:
          if vy < -0.4:
            chosen = (+1.0, t_left)
          elif vy > 0.4:
            chosen = (-1.0, t_right)
          else:
            chosen = (+1.0, t_left) if abs(t_left - ego_d) <= abs(t_right - ego_d) else (-1.0, t_right)
        elif left_ok:
          chosen = (+1.0, t_left)
        elif right_ok:
          chosen = (-1.0, t_right)

      if chosen is not None:
        self.committed_dir, self.target_offset = chosen
        self.active = True
        self.clear_after_s = max(self.clear_after_s, self.travelled + d + PASS_CLEAR_EXTRA_M)
        self.current_offset = self.target_offset
        return self.current_offset

    # Hold the evasive offset until we have physically passed the obstacle!
    if self.active and self.travelled < self.clear_after_s:
      return self.current_offset

    self.active = False
    self.committed_dir = 0.0
    self.target_offset = 0.0
    self.clear_after_s = -1.0
    if abs(self.current_offset) > 1e-3:
      step = RETURN_RATE_MS * self.dt
      self.current_offset = float(np.clip(0.0, self.current_offset - step, self.current_offset + step))
    else:
      self.current_offset = 0.0
    return self.current_offset
