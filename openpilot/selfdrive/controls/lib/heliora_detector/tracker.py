"""Tiny IoU tracker that estimates longitudinal and lateral velocity.

As in ByteTrack (https://arxiv.org/abs/2110.06864), a box that the detector is not sure of counts when it continues a track that it was
sure of. Somebody far away is often hard to see in one look and easy in the next. Not for vehicles: the driving model sees those, and on
recorded drives it put ten times as many that aren't there in our path.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from openpilot.selfdrive.controls.lib.heliora_detector.geometry import Position, closing_speed
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import PLANNER_PROB, Detection


MARGIN_PX = 4.0  # view pixels. Far away people are 10 wide, and a bump in the road moves the whole picture by 5


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
  a, b = ((x1 - MARGIN_PX, y1 - MARGIN_PX, x2 + MARGIN_PX, y2 + MARGIN_PX) for x1, y1, x2, y2 in (a, b))
  xx1 = max(a[0], b[0])
  yy1 = max(a[1], b[1])
  xx2 = min(a[2], b[2])
  yy2 = min(a[3], b[3])
  inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
  area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
  area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
  return inter / max(1e-6, area_a + area_b - inter)


@dataclass
class Track:
  track_id: int
  cls: str
  d_rel: float
  y_rel: float
  v_lead: float
  v_lat: float
  prob: float
  box: tuple[float, float, float, float]
  age: int = 1
  misses: int = 0
  view: str = "far"
  d_rel_std: float = 0.0
  y_rel_std: float = 0.0
  since_seen_s: float = 0.0
  sure: bool = False  # the detector was sure of it at least once


MAX_UNSEEN_S = 1.0
FAST_V = 30.0 / 3.6  # m/s


def wide_camera_turn(frame: int, v_ego: float) -> bool:
  """Whether this frame goes to the wide camera. It finds people within about 15 m only, which is of little use when driving
  faster, while more looks through the road camera show sooner whether somebody is stepping out."""
  return frame % 4 == 3 if v_ego > FAST_V else frame % 2 == 1


@dataclass
class ObjectTracker:
  next_id: int = 1
  tracks: list[Track] = field(default_factory=list)

  def update(self, detections: list[tuple[Detection, Position]], dt: float, v_ego: float, view: str = "far") -> list[Track]:
    """
    dt is the time since the last frame of any view. The views take turns, so each track is only compared with
    its own view, over the time since that view last saw it. Boxes are in pixels of the view.
    """
    unmatched = set(range(len(detections)))
    for tr in self.tracks:
      tr.since_seen_s += dt
      if tr.view != view:
        continue
      best_i = -1
      best_iou = 0.25
      for i in unmatched:
        det, _ = detections[i]
        if det.cls != tr.cls:
          continue
        iou = _iou(tr.box, det.box)
        if iou > best_iou:
          best_iou = iou
          best_i = i
      if best_i < 0:
        tr.misses += 1
        continue
      unmatched.remove(best_i)
      det, pos = detections[best_i]
      tr.v_lead = closing_speed(tr.d_rel, pos.ahead, tr.since_seen_s, v_ego)
      tr.v_lat = (pos.left - tr.y_rel) / max(tr.since_seen_s, 1e-3)
      tr.d_rel, tr.y_rel, tr.d_rel_std, tr.y_rel_std = pos.ahead, pos.left, pos.ahead_std, pos.left_std
      tr.sure |= det.cls != "vehicle" and det.prob >= PLANNER_PROB
      tr.prob = max(det.prob, PLANNER_PROB) if tr.sure else det.prob
      tr.box = det.box
      tr.age += 1
      tr.misses = 0
      tr.since_seen_s = 0.0

    for i in unmatched:
      det, pos = detections[i]
      self.tracks.append(Track(
        track_id=self.next_id,
        cls=det.cls,
        d_rel=pos.ahead,
        y_rel=pos.left,
        v_lead=max(0.0, v_ego),
        v_lat=0.0,
        prob=det.prob,
        sure=det.cls != "vehicle" and det.prob >= PLANNER_PROB,
        box=det.box,
        view=view,
        d_rel_std=pos.ahead_std,
        y_rel_std=pos.left_std,
      ))
      self.next_id += 1

    self.tracks = [t for t in self.tracks if t.misses <= 4 and t.since_seen_s <= MAX_UNSEEN_S]
    return list(self.tracks)
