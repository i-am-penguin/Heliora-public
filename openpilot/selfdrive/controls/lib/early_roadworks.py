"""Early, gentle slowing for cones, barrels (both published as cones), tapers and stationary debris.

Uses only the existing detector tracks. It can only lower the acceleration. A single sighting never starts this slowing.
Parallel cones beside an open lane are not a taper.
"""
from __future__ import annotations

import math

import numpy as np

MIN_DECEL = 0.30          # m/s^2; below this, don't brake for a distant obstacle
COMFORT_DECEL = 1.8       # m/s^2
MAX_DECEL = 3.0           # m/s^2, the same limit as the existing road obstacle braking
COMFORT_JERK = 1.5        # m/s^3
URGENT_JERK = 3.5         # m/s^3
RELEASE_JERK = 1.5        # m/s^3
GAP_M = 4.0
DELAY_S = 0.4
TAPER_DECEL = 1.8         # m/s^2, a predicted taper only eases off; a confirmed obstacle in the path keeps the existing braking
CORRIDOR_M = 1.15         # where a taper starts to take the car's path
TAPER_MIN_SLOPE = 0.025   # m toward our path per m along the road
TAPER_MAX_AHEAD_M = 75.0


def taper_distance(road) -> float:
  """Distance to where a confirmed row of cones or barrels closes our path. Infinite for no taper."""
  result = math.inf
  cones = [o for o in road.found if o.cls == "cone" and -12.0 < road.ahead(o) < 80.0 and abs(o.y) < 4.5
           and (road.t - o.seen_t < 2.5 or road.ahead(o) < 12.0)]
  if len(cones) < 3:
    return result
  for side in (-1.0, 1.0):
    pts = sorted((o for o in cones if -0.8 < side * o.y < 4.5), key=lambda o: o.s)
    if len(pts) < 3:
      continue
    x = np.array([road.ahead(o) for o in pts], dtype=float)
    z = np.array([side * o.y for o in pts], dtype=float)
    w = np.array([min(o.looks, 3) for o in pts], dtype=float)
    # Fit around the line supported by the most observations, so one misplaced box does not make a taper.
    best = None
    best_score = 0.0
    n = len(pts)
    step = max(1, math.ceil(n / 12))
    for i in range(0, n, step):
      for j in range(i + 1, n, step):
        dx = x[j] - x[i]
        if dx < 8.0 or dx > 60.0:
          continue
        slope = (z[j] - z[i]) / dx
        residual = np.abs(z - (z[i] + slope * (x - x[i])))
        inside = residual < 0.55
        score = float(w[inside].sum())
        if score > best_score:
          best, best_score = inside, score
    if best is None or int(best.sum()) < 3:
      continue
    selected = [o for o, ok in zip(pts, best, strict=True) if ok]
    if sum(o.looks for o in selected) < 4 or not any(o.looks >= 2 for o in selected):
      continue
    xx, zz, ww = x[best], z[best], w[best]
    span = float(xx.max() - xx.min())
    if span < 10.0:
      continue
    mx, mz = np.average(xx, weights=ww), np.average(zz, weights=ww)
    var = float(np.average((xx - mx) ** 2, weights=ww))
    if var < 1.0:
      continue
    slope = float(np.average((xx - mx) * (zz - mz), weights=ww)) / var
    if not -0.25 <= slope <= -TAPER_MIN_SLOPE:
      continue
    # The farther half must also be closer to our path than the nearer half.
    half = len(xx) // 2
    if float(np.median(zz[:half]) - np.median(zz[-half:])) < 0.35:
      continue
    # Extrapolate only a row that clearly converges, using every cone seen on that side. Otherwise require a cone that is
    # already entering our path, because noisy sightings of a parallel row can look like a taper.
    if not any(side * o.y <= 1.3 and road.ahead(o) > 0.0 for o in selected):
      amx, amz = np.average(x, weights=w), np.average(z, weights=w)
      avar = float(np.average((x - amx) ** 2, weights=w))
      all_slope = float(np.average((x - amx) * (z - amz), weights=w)) / avar if avar > 1.0 else 0.0
      flat = float(np.average((z - amz) ** 2, weights=w))
      fitted = float(np.average((z - (amz + all_slope * (x - amx))) ** 2, weights=w))
      confirmed = sum(o.looks >= 2 for o in selected)
      if not (confirmed >= 3 and -0.25 <= all_slope <= -0.028 and fitted <= 0.25 * flat and fitted <= 0.25 ** 2):
        continue
    # Two confirmed rows on opposite sides leave an open corridor, unless something was seen well inside it.
    left = sum(o.y >= 1.6 for o in cones if o.looks >= 2)
    right = sum(o.y <= -1.6 for o in cones if o.looks >= 2)
    if left >= 2 and right >= 2 and not any(abs(o.y) < 0.9 and o.looks >= 2 for o in selected):
      continue
    cross = float(mx + (CORRIDOR_M - mz) / slope)
    if 0.0 < cross <= TAPER_MAX_AHEAD_M and cross <= float(xx.max()) + 24.0:
      result = min(result, cross)
  return result


def closing_on_debris(o) -> bool:
  driven = o.last_travelled - o.first_travelled
  closing = (o.first_s - o.first_travelled) - (o.last_s - o.last_travelled)
  return driven >= 1.5 and closing > 0.75 * driven


def doubtful_cone(road, o) -> bool:
  """A single sighting near the edge of our path, beside a repeatedly seen row that leaves the path open."""
  if o.cls != "cone" or o.looks != 1 or abs(o.y) < 0.85:
    return False
  neighbors = [p for p in road.found if p is not o and p.cls == "cone" and p.looks >= 2 and abs(p.s - o.s) < 25.0]
  if sum(abs(p.y) >= 1.65 for p in neighbors) < 2:
    return False
  if any(p.chance_in_way() > 0.6 for p in neighbors):
    return False
  side = 1.0 if o.y >= 0.0 else -1.0
  same = sorted((p for p in neighbors if side * p.y > 0.0), key=lambda p: p.s)
  if len(same) >= 2:
    a, b = same[0], same[-1]
    if b.s - a.s >= 8.0 and (side * b.y - side * a.y) / (b.s - a.s) < -TAPER_MIN_SLOPE:
      return False
  return True


class EarlyRoadworks:
  def __init__(self, dt: float):
    self.dt = dt
    self.reset()

  def reset(self) -> None:
    self.a = math.inf
    self.taper_s = math.inf
    self._taper_key = None
    self._taper_t = -math.inf

  def needed(self, road, v_ego: float) -> float:
    out = math.inf
    if v_ego < 2.0:
      return out
    for o in road.found:
      d = road.ahead(o)
      if d <= 0.0 or o.looks < 2:
        continue
      chance = o.chance_in_way()
      gap = d - GAP_M - v_ego * DELAY_S
      need = v_ego ** 2 / (2.0 * max(gap, 1.0))
      if o.stands and chance > 0.80 and abs(o.y) <= 0.96 + o.half_width - 0.15:
        if need >= MIN_DECEL:
          # Slow down gently first; only a clearly confirmed, imminent obstacle gets firmer braking.
          limit = MAX_DECEL if need > 2.5 and o.looks >= 3 else COMFORT_DECEL
          out = min(out, -min(need, limit))
      elif not o.stands and o.cls == "debris" and o.looks >= 3 and chance > 0.90 and abs(o.y) < 0.6 and closing_on_debris(o):
        # Seen repeatedly in the middle of our path, but too briefly to prove it stands. Ease off only if the
        # first sightings are consistent with a stationary object. Moving luggage keeps its distance from us.
        if need >= MIN_DECEL:
          out = min(out, -min(need, 1.2))

    # Recompute only when the detector adds or changes what is mapped, at most as often as new looks arrive.
    key = tuple((id(o), o.looks, o.seen_t) for o in road.found if o.cls == "cone")
    if key != self._taper_key or road.t - self._taper_t >= 0.5:
      found = taper_distance(road)
      self.taper_s = road.travelled + found if math.isfinite(found) else math.inf
      self._taper_key, self._taper_t = key, road.t
    cross = self.taper_s - road.travelled if math.isfinite(self.taper_s) else math.inf
    if cross <= 0.0:
      cross = math.inf
    if math.isfinite(cross):
      target = 25.0 / 3.6
      if v_ego > target:
        need = (v_ego ** 2 - target ** 2) / (2.0 * max(cross - 2.0 - v_ego * DELAY_S, 1.0))
        if need >= MIN_DECEL:
          out = min(out, -min(need, TAPER_DECEL))
    return out

  def update(self, road, v_ego: float, active: bool) -> float:
    if not active:
      self.reset()
      return math.inf
    wanted = self.needed(road, v_ego)
    if not math.isfinite(wanted):
      if not math.isfinite(self.a):
        return math.inf
      self.a += RELEASE_JERK * self.dt
      if self.a >= 0.0:
        self.a = math.inf
      return self.a
    current = 0.0 if not math.isfinite(self.a) else min(self.a, 0.0)
    jerk = URGENT_JERK if wanted < -COMFORT_DECEL else COMFORT_JERK
    self.a = float(np.clip(wanted, current - jerk * self.dt, current + RELEASE_JERK * self.dt))
    return self.a
