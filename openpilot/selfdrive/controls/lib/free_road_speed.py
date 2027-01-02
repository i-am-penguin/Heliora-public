"""Speed on a road without lane markings: slow for tight gaps, stop where there is no room, don't outrun what is seen.

On a road without a center line the rules of who is where are up to the drivers, and the room that is left decides. An
oncoming car, a parked car or a cart take their part of the free road alike, so this needs no guess of what they are up to:
it slows down with the room beside them, and where a car can't fit it stops, waits, and drives on once the road is free.
The rules follow Autoware's obstacle_slow_down and bidirectional_traffic (Apache-2.0), but no code is taken from it. The
speeds are what the faster human drivers in Argoverse 2 did in gaps of the same width.

This can only lower the planner's acceleration. It brakes gently, so everything that must stop the car still has to.
"""
import math
import numpy as np

from openpilot.selfdrive.controls.lib.keep_right import LEAD_MARGIN, NearestLead
from openpilot.selfdrive.heliora.road_vision import DISTANCES

CLEAR_LINE_PROB = 0.5
MAX_SPEED = 20.0         # m/s (v6)
V7_MAX_SPEED = 26.0      # m/s (~94 km/h) for unmarked high-speed UAE roads
MAX_SCAN_AGE = 1.5       # s
CONFIRM_TIME = 0.5       # s
SCAN_MEMORY = 2.5        # s, there are two looks a second

GAP_WIDTHS = (2.3, 3.0, 4.0, 5.0, 6.5)    # m of free road, the car is 2.1 m wide with its mirrors
GAP_SPEEDS = (4.0, 6.0, 7.5, 9.5, 17.0)  # m/s
V7_GAP_WIDTHS = (2.3, 3.0, 4.0, 5.0, 6.0, 6.5)
V7_GAP_SPEEDS = (4.0, 6.0, 7.5, 9.5, 14.5, 30.0)
V7_GAP_MAX_WIDTH = 6.2   # m, wider roads are not narrow gaps
V7_GAP_MAX_DECEL = 0.9   # m/s^2, gentle comfort slowing for tight gaps
GAP_RANGE = 30.0         # m
FAR_ALLOWANCE = 0.05     # m per m beyond 10 m. A cell of the road model gets wider, and a cell with a car in it isn't free
CELL = 3.0               # m along the road
MIN_LOOKS = 3             # one look has one or two points in a cell
MIN_SCANS = 3

UNSEEN_SPEED = 9.0       # m/s, no edge on either side: an open area or a wide junction
SEEN_FAR = 34.0          # m, the free road goes on
END_JUMP = (-12.0, 4.0)  # m along the road between looks. What stands there may come closer, but it doesn't run away or appear from nowhere
V7_BLOCK_JUMP = (-18.0, 1.8)  # m, stationary/oncoming objects don't move away with the car; rejects fixed-distance false looks
ONCOMING_SPEED = 2.0     # m/s
CLEAR_BEYOND = 4.0       # m, the road is free again once it is seen free this far past the spot
GAS_PAUSE = 5.0          # s, the driver knows better
END_MARGIN = 5.0         # m
V7_STOP_MARGIN = 3.5     # m
STOP_ROOM = 2.0          # m, don't creep closer
END_SPEED = 5.0          # m/s, the road may only look different there, such as sand or a shadow
LEAD_END_MARGIN = 10.0   # m, the car ahead has its own rules

START_DECEL = 0.7        # m/s^2, not worth braking below this
V7_GENTLE_START = 0.30   # m/s^2, start gentle sight/track slowing earlier so peak decel stays smooth
KEEP_DECEL = 0.3
MAX_DECEL = 1.5
BLOCK_LOOKS = 2
STOP_MAX_DECEL = 3.0      # once BLOCK_LOOKS + 1 looks agree (v6)
V7_COMFORT_STOP_DECEL = 3.35  # m/s^2 comfortable stop target (strictly under ISO 3.5 harsh threshold)
V7_EMERGENCY_DECEL = 7.0     # m/s^2 emergency cap ONLY when collision is otherwise unavoidable
BRAKE_JERK = 2.0         # m/s^3
V7_GENTLE_JERK = 1.2     # m/s^3 for comfort slowing
V7_STOP_JERK = 3.1       # m/s^3 for normal confirmed stops (strictly under ISO 3.5 jerk threshold)
V7_EMERGENCY_JERK = 7.5  # m/s^3 emergency ramp
RELEASE_JERK = 1.0
V7_RELEASE_JERK = 1.6    # m/s^3 smooth, crisp resume once obstacle clears
NO_LIMIT = 10.0          # m/s^2

# Sight-distance speed limit parameters (v7): never outrun visible clear road (unmarked / night / crests)
V7_SIGHT_DECEL = 2.4     # m/s^2 comfortable stop if an obstacle appears at sight limit
V7_SIGHT_REACT = 0.90    # s perception + brake ramp
V7_SIGHT_MARGIN = 3.5    # m
V7_SIGHT_MAX_DECEL = 0.95 # m/s^2 gentle slowing toward sight speed (never a false or harsh brake)
V7_DAYLIGHT_UNMARKED_MAX = 13.0  # m/s (~47 km/h) safe speed for 36 m road-vision / 51 m detector horizon

# Detector track fusion parameters (v7)
V7_TRACK_HALF_CAR = 1.05
V7_TRACK_MIN_HITS = 2    # 2 consecutive frames confirms real track quickly
V7_TRACK_MIN_PROB = 0.55
V7_TRACK_TTL = 0.30      # s, clears quickly when obstacle leaves

# Verified-clear-space evasive assist (v7): ONLY when braking alone cannot comfortably stop in time
V7_EVASIVE_MAX_LAT_A = 1.35  # m/s^2 (strictly below ghost-swerve 1.5 m/s^2 limit)
V7_EVASIVE_CLEAR_MARGIN = 0.35  # m extra clearance to road edge and any other obstacle


def decel_to(v_ego: float, speed: float, distance: float) -> float:
  return max(0.0, (v_ego ** 2 - speed ** 2) / (2.0 * max(distance, 1.0)))


def sight_speed_limit(clear_to: float) -> float:
  """Maximum speed from which the car can comfortably stop within clear_to meters."""
  if clear_to >= SEEN_FAR:
    return V7_DAYLIGHT_UNMARKED_MAX
  d = max(clear_to - V7_SIGHT_MARGIN, 2.0)
  at = V7_SIGHT_DECEL * V7_SIGHT_REACT
  return min(V7_DAYLIGHT_UNMARKED_MAX, max(END_SPEED, -at + math.sqrt(at * at + 2.0 * V7_SIGHT_DECEL * d)))


def _smooth_stop_decel(v_ego: float, dist_to_obj: float, margin: float = V7_STOP_MARGIN) -> tuple[float, float, bool]:
  """Compute smooth stopping deceleration and whether emergency authority is needed.

  Targets stopping `margin` meters before the obstacle at <= 3.35 m/s^2 (under ISO 3.5 harsh
  threshold), and escalates to emergency braking ONLY if collision distance (dist_to_obj - 0.8 m)
  physically requires > 3.35 m/s^2.
  """
  room = dist_to_obj - margin
  ramp_d = 0.75 * v_ego if v_ego > 3.0 else 0.0
  eff_room = max(room - ramp_d, 1.5)
  need = decel_to(v_ego, 0.0, eff_room)
  # Chauffeur stop: ease braking gently near standstill when safe clearance remains
  if v_ego < 3.5 and dist_to_obj > 2.0:
    need = min(need, max(1.0 + 0.45 * v_ego, decel_to(v_ego, 0.0, max(dist_to_obj - 1.2, 1.0))))
  if dist_to_obj < margin + STOP_ROOM and v_ego < 1.0:
    need = max(need, 1.1)
  # Check emergency strictly against actual collision distance (dist_to_obj - 0.8 m), NOT comfort margin!
  coll_room = max(dist_to_obj - 0.8 - (0.30 * v_ego if v_ego > 4.0 else 0.0), 0.5)
  coll_need = decel_to(v_ego, 0.0, coll_room)
  is_emergency = (v_ego > 4.0) and (coll_need > V7_COMFORT_STOP_DECEL)
  if is_emergency:
    need = max(need, coll_need)
  cap = V7_EMERGENCY_DECEL if is_emergency else V7_COMFORT_STOP_DECEL
  return need, cap, is_emergency


class FreeRoadSpeed:
  def __init__(self, dt: float, v7_enabled: bool = False) -> None:
    self.dt = dt
    self.v7_enabled = v7_enabled
    self.reset()

  def reset(self) -> None:
    self.travelled = 0.0
    # age, travelled when it was taken, distances, widths, end of the free road, whether something stands there
    self.looks: list[tuple[float, float, np.ndarray, np.ndarray, float, bool]] = []
    self.lead = NearestLead()
    self.unmarked_for = 0.0
    self.braking = False
    self.accel = NO_LIMIT
    self.reason = ""
    self.should_stop = False
    self.blocked_at: float | None = None  # on the same scale as travelled
    self.closing = 0.0
    self.block_looks = 0
    self.paused_for = 0.0
    # v7 detector track memory: track_id -> [hits, age, x, y, vx, width, kind]
    self._tracks: dict[int, list] = {}
    self._emergency = False
    self.evasive_lat_accel = 0.0
    self._last_edges: tuple[float, float] = (float("nan"), float("nan"))

  def update_tracks(self, tracks) -> None:
    """Ingest latest helioraObjectTracks (list of track objects or None)."""
    if not self.v7_enabled:
      return
    for tid in list(self._tracks):
      self._tracks[tid][1] += self.dt
      if self._tracks[tid][1] > V7_TRACK_TTL:
        del self._tracks[tid]
    if not tracks:
      return
    for tr in tracks:
      prob = float(getattr(tr, "prob", getattr(tr, "score", 0.0)))
      if prob < V7_TRACK_MIN_PROB:
        continue
      tid = int(getattr(tr, "trackId", getattr(tr, "id", 0)))
      x = float(getattr(tr, "x", getattr(tr, "dRel", 0.0)))
      y = float(getattr(tr, "y", getattr(tr, "yRel", 0.0)))
      vx = float(getattr(tr, "vx", getattr(tr, "vRel", 0.0)))
      width = float(getattr(tr, "width", 1.8))
      kind = str(getattr(tr, "kind", getattr(tr, "label", "vehicle")))
      if x <= 0.5 or x > 80.0:
        continue
      prev = self._tracks.get(tid)
      hits = (prev[0] + 1) if prev is not None else 1
      self._tracks[tid] = [hits, 0.0, x, y, vx, width, kind]

  def add_scan(self, distances, left, right, clear_to: float, blocked_by_object: bool, age: float, v_ego: float) -> None:
    """A new look at the road, taken age seconds ago."""
    if age < MAX_SCAN_AGE:
      l_arr = np.asarray(left, dtype=float)
      r_arr = np.asarray(right, dtype=float)
      d_arr = np.asarray(distances, dtype=float)
      near = d_arr <= 18.0
      l_near = l_arr[near & np.isfinite(l_arr)]
      r_near = r_arr[near & np.isfinite(r_arr)]
      if len(l_near) and len(r_near):
        self._last_edges = (float(np.median(l_near)), float(np.median(r_near)))
      widths = r_arr - l_arr
      widths += FAR_ALLOWANCE * np.maximum(d_arr - 10.0, 0.0)
      widths = np.where(d_arr < min(self.lead.distance - LEAD_MARGIN, GAP_RANGE), widths, np.nan)
      self.block_looks = self.block_looks + 1 if blocked_by_object and clear_to < SEEN_FAR else 0
      self.looks.append((age, self.travelled - v_ego * age, d_arr, widths, clear_to, blocked_by_object))

  def update(self, model, v_ego: float, gas_pressed: bool = False) -> float:
    """Returns the highest acceleration it allows."""
    self.paused_for = GAS_PAUSE if gas_pressed else self.paused_for - self.dt
    if self.paused_for > 0.0:
      paused_for = self.paused_for
      self.reset()
      self.paused_for = paused_for
      return NO_LIMIT
    self.travelled += v_ego * self.dt
    self.lead.update(model, self.dt)
    self.looks = [(look[0] + self.dt, *look[1:]) for look in self.looks if look[0] < SCAN_MEMORY]
    max_v = V7_MAX_SPEED if self.v7_enabled else MAX_SPEED
    unmarked = len(model.laneLineProbs) == 4 and max(model.laneLineProbs) < CLEAR_LINE_PROB and v_ego < max_v
    self.unmarked_for = self.unmarked_for + self.dt if unmarked else 0.0

    decel, limit, self.reason, self.should_stop, self._emergency = 0.0, MAX_DECEL, "", False, False
    self.evasive_lat_accel = 0.0
    hold_v: float | None = None
    if self.unmarked_for > CONFIRM_TIME:
      candidates = []
      if len(self.looks) >= MIN_SCANS:
        g_decel, g_cap, g_reason, g_v = self._gaps(v_ego)
        candidates.append((g_decel, g_cap, g_reason, False, g_v))
        candidates.append(self._end(v_ego))
      if self.v7_enabled and self._tracks:
        candidates.append(self._track_hazard(v_ego))
      if candidates:
        decel, limit, self.reason, self._emergency, hold_v = max(candidates, key=lambda need: need[0])

    start_thresh = V7_GENTLE_START if (self.v7_enabled and self.reason in ("sight limit", "track blocked", "blocked")) else START_DECEL
    self.braking = decel > (KEEP_DECEL if self.braking else start_thresh)
    if not self.braking:
      self.reason = ""
      self._emergency = False

    if self.v7_enabled:
      # Compute verified-clear-space evasive assist ONLY when braking for a confirmed in-path obstacle
      if self.braking and self.reason in ("track blocked", "blocked"):
        self.evasive_lat_accel = self._evasive_steer(v_ego)

      if self.braking:
        wanted = -min(decel, limit)
      elif hold_v is not None and v_ego >= hold_v - 1.0:
        wanted = float(np.clip(0.5 * (hold_v - v_ego), -limit, 0.4))
      else:
        wanted = NO_LIMIT

      if self._emergency:
        jerk_lim = V7_EMERGENCY_JERK
      elif self.reason in ("blocked", "track blocked"):
        jerk_lim = V7_STOP_JERK
      else:
        jerk_lim = V7_GENTLE_JERK

      if wanted < self.accel:
        base = min(self.accel, 0.5)
        self.accel = max(wanted, base - jerk_lim * self.dt)
      elif self.accel < 1.0:
        self.accel = min(wanted, self.accel + V7_RELEASE_JERK * self.dt)
        if wanted == NO_LIMIT and self.accel >= 1.0:
          self.accel = NO_LIMIT
      else:
        self.accel = wanted
    else:
      wanted = -min(decel, limit) if self.braking else NO_LIMIT
      if wanted < self.accel:
        self.accel = max(wanted, min(self.accel, 0.0) - BRAKE_JERK * self.dt)
      elif self.accel < 0.0:
        self.accel = min(wanted, self.accel + RELEASE_JERK * self.dt)
      else:
        self.accel = wanted

    self.should_stop = self.reason in ("blocked", "track blocked") and v_ego < 0.5
    return self.accel

  def _evasive_steer(self, v_ego: float) -> float:
    """Verified-clear-space evasive lateral acceleration (+right, -left) ONLY when stopping is tight.

    Strictly gated to prevent ghost swerves:
    - Requires a confirmed (>= 3 hits) in-path detector track inside tight stopping distance.
    - Only steers into a side verified clear by BOTH road edges and free of other tracks.
    - Bounded to <= V7_EVASIVE_MAX_LAT_A (1.35 m/s^2).
    """
    if v_ego < 2.0 or not self._tracks:
      return 0.0
    left_edge, right_edge = self._last_edges
    if not (math.isfinite(left_edge) and math.isfinite(right_edge)):
      return 0.0

    # Find nearest confirmed in-path obstacle whose stopping margin is tight or grazing
    threat = None
    for tid, (hits, age, x, y, vx, width, kind) in self._tracks.items():
      if hits < 3 or age > 0.20 or x > 22.0:
        continue
      half_obj = 0.5 * width
      overlap = (V7_TRACK_HALF_CAR + half_obj + 0.05) - abs(y)
      if overlap <= 0.0:
        continue
      need = decel_to(v_ego, max(0.0, vx), max(x - 1.5, 0.5))
      # Only steer if stopping alone is tight (> 2.8 m/s^2) or grazing a parked/edge obstacle (< 12 m)
      if need > 2.8 or (x < 18.0 and overlap < 0.90):
        if threat is None or x < threat[1]:
          threat = (tid, x, y, half_obj)
    if threat is None:
      return 0.0

    threat_id, tx, ty, thalf = threat
    # Candidate shifts: left (-shift) or right (+shift) to clear the obstacle with 0.25 m margin
    shift_left = (ty - thalf) - (V7_TRACK_HALF_CAR + 0.25)   # negative (steer left)
    shift_right = (ty + thalf) + (V7_TRACK_HALF_CAR + 0.25)  # positive (steer right)

    def side_is_clear(shift: float) -> bool:
      # Must stay strictly inside verified road edges with margin
      if shift - V7_TRACK_HALF_CAR < left_edge + V7_EVASIVE_CLEAR_MARGIN:
        return False
      if shift + V7_TRACK_HALF_CAR > right_edge - V7_EVASIVE_CLEAR_MARGIN:
        return False
      # Must not conflict with any other detected obstacle in the corridor
      for tid, (hits, age, x, y, vx, width, _k) in self._tracks.items():
        if tid == threat_id or age > 0.25:
          continue
        if -5.0 <= x <= tx + 15.0:
          if abs(shift - y) < V7_TRACK_HALF_CAR + 0.5 * width + V7_EVASIVE_CLEAR_MARGIN:
            return False
      return True

    options = []
    if shift_left < 0.0 and side_is_clear(shift_left):
      options.append(shift_left)
    if shift_right > 0.0 and side_is_clear(shift_right):
      options.append(shift_right)
    if not options:
      return 0.0
    best_shift = min(options, key=abs)
    return float(np.clip(2.0 * best_shift, -V7_EVASIVE_MAX_LAT_A, V7_EVASIVE_MAX_LAT_A))

  def _gaps(self, v_ego: float) -> tuple[float, float, str, float | None]:
    ahead = np.concatenate([distances + travelled - self.travelled for _, travelled, distances, *_ in self.looks])
    widths = np.concatenate([look[3] for look in self.looks])
    seen = np.isfinite(widths) & (ahead > 0.0)
    cells, widths = (ahead[seen] // CELL).astype(int), widths[seen]
    need = 0.0
    min_target_v: float | None = None
    g_w = V7_GAP_WIDTHS if self.v7_enabled else GAP_WIDTHS
    g_s = V7_GAP_SPEEDS if self.v7_enabled else GAP_SPEEDS
    for cell in np.unique(cells):
      here = widths[cells == cell]
      if len(here) >= MIN_LOOKS:
        med = float(np.median(here))
        if self.v7_enabled and med >= V7_GAP_MAX_WIDTH:
          continue
        v_target = float(np.interp(med, g_w, g_s))
        if min_target_v is None or v_target < min_target_v:
          min_target_v = v_target
        need = max(need, decel_to(v_ego, v_target, (cell + 0.5) * CELL))
    cap = V7_GAP_MAX_DECEL if self.v7_enabled else MAX_DECEL
    return need, cap, "narrow gap", min_target_v

  def _track_hazard(self, v_ego: float) -> tuple[float, float, str, bool, float | None]:
    """v7: Early smooth braking for confirmed in-path detector tracks on unmarked roads."""
    best: tuple[float, float, str, bool, float | None] = (0.0, MAX_DECEL, "", False, None)
    for hits, age, x, y, vx, width, kind in self._tracks.values():
      if hits < V7_TRACK_MIN_HITS or age > 0.20:
        continue
      if self.lead.distance < x + 8.0 and abs(y) < 1.2:
        continue
      half_obj = 0.5 * width
      in_path = abs(y) < (V7_TRACK_HALF_CAR + half_obj + 0.05)
      if in_path and vx < v_ego - 1.0:
        closing = max(0.0, -vx) if vx < -1.0 else 0.0
        if closing > 0.0 and v_ego > 0.1:
          dist_eff = max(0.5, x * v_ego / (v_ego + closing))
        else:
          dist_eff = max(0.5, x)
        if vx > 0.5:
          need = decel_to(v_ego, vx, max(0.5, dist_eff - V7_STOP_MARGIN))
          cap, is_em = V7_COMFORT_STOP_DECEL, False
        else:
          need, cap, is_em = _smooth_stop_decel(v_ego, dist_eff)
        if need > best[0]:
          best = (need, cap, "track blocked", is_em, None)
      elif kind in ("pedestrian", "cyclist") and abs(y) < V7_TRACK_HALF_CAR + half_obj + 1.0 and x < 35.0:
        need = decel_to(v_ego, 9.0, max(x - 5.0, 2.0))
        if need > best[0]:
          best = (need, V7_GAP_MAX_DECEL, "edge vrU", False, 9.0)
    return best

  def _end(self, v_ego: float) -> tuple[float, float, str, bool, float | None]:
    last = self.looks[-MIN_SCANS:]
    ends = np.array([clear_to + travelled for _, travelled, _, _, clear_to, _ in last])
    self._follow_block(last[-BLOCK_LOOKS:], ends[-BLOCK_LOOKS:])
    if self.blocked_at is not None:
      margin = V7_STOP_MARGIN if self.v7_enabled else END_MARGIN
      room = (self.blocked_at - self.travelled) * v_ego / (v_ego + self.closing) if v_ego > 0.1 else self.blocked_at - self.travelled
      if self.v7_enabled:
        if self.block_looks >= BLOCK_LOOKS:
          need, limit, is_em = _smooth_stop_decel(v_ego, room, margin)
        else:
          need = decel_to(v_ego, 0.0, room - margin)
          limit, is_em = MAX_DECEL, False
        return (max(need, START_DECEL + 0.1) if room < margin + STOP_ROOM else need), limit, "blocked", is_em, None
      need = decel_to(v_ego, 0.0, room - margin)
      limit = STOP_MAX_DECEL if self.block_looks > BLOCK_LOOKS else MAX_DECEL
      return (max(need, START_DECEL + 0.1) if room < margin + STOP_ROOM else need), limit, "blocked", False, None
    if not any(np.isfinite(look[3]).any() for look in self.looks):
      return decel_to(v_ego, UNSEEN_SPEED, 3.0 * v_ego), 1.0, "no road edges", False, UNSEEN_SPEED
    if self._steady(last, ends) and not last[-1][5]:
      cap = 0.85 if self.v7_enabled else 1.0
      return decel_to(v_ego, END_SPEED, float(np.median(ends)) - self.travelled - END_MARGIN), cap, "free road ends", False, END_SPEED
    # v7: Sight-distance speed limit on unmarked roads (daylight 36 m horizon, night 26 m, crests 20 m)
    if self.v7_enabled and all(not look[5] for look in last[-2:]):
      clear_recent = np.array([look[4] for look in last[-2:]])
      if np.all(clear_recent > 0.0):
        vis_d = float(np.min(clear_recent))
        v_safe = sight_speed_limit(vis_d)
        if v_ego > v_safe + 0.4:
          need = decel_to(v_ego, v_safe, max(2.0 * v_ego, 12.0))
          return need, V7_SIGHT_MAX_DECEL, "sight limit", False, v_safe
        return 0.0, V7_SIGHT_MAX_DECEL, "sight limit", False, v_safe
    return 0.0, MAX_DECEL, "", False, None

  def _steady(self, last: list, ends: np.ndarray, is_block: bool = False) -> bool:
    """The last looks agree on where the free road ends, and it isn't at the car ahead."""
    jumps = np.diff(ends)
    lo, hi = V7_BLOCK_JUMP if (self.v7_enabled and is_block) else END_JUMP
    return all(0.0 < look[4] < SEEN_FAR for look in last) and lo < jumps.min() and jumps.max() < hi and       self.lead.distance > np.median(ends) - self.travelled + LEAD_END_MARGIN

  def _follow_block(self, last: list, ends: np.ndarray) -> None:
    """Remember where something stands in the way, also when it is too close to be seen, until the road is seen free there."""
    if self._steady(last, ends, is_block=True) and all(look[5] for look in last):
      closing = (ends[0] - ends[-1]) / max(last[0][0] - last[-1][0], self.dt)
      self.closing = closing if closing > ONCOMING_SPEED else 0.0
      self.blocked_at = float(ends[-1]) - self.closing * last[-1][0]
    elif self.blocked_at is not None:
      self.blocked_at -= self.closing * self.dt
      clear_check = ends[-1] if (self.v7_enabled and not self._tracks) else min(ends[-2:])
      if self.lead.distance < np.inf or clear_check > max(self.blocked_at, self.travelled + DISTANCES[0]) + CLEAR_BEYOND:
        self.blocked_at = None
