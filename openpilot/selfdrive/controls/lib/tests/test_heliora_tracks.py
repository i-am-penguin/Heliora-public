"""Detector output from pixel box to published message to braking lead, with boxes drawn by a pinhole camera."""
import pytest

import openpilot.cereal.messaging as messaging
from openpilot.selfdrive.controls.lib.crossing_users import CrossingUsers
from openpilot.selfdrive.controls.lib.heliora_detector.detectord import _publish
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.selfdrive.controls.lib.heliora_detector.geometry import OVERHANG_M, Position, RoadCamera
from openpilot.selfdrive.controls.lib.heliora_detector.tracker import ObjectTracker
from openpilot.selfdrive.controls.lib.heliora_detector.views import FAR, VIEW_W, WIDE
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import Detection
from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import leads_from_object_tracks

CAMERA_M, DT = 1.22, 0.1
COMMA = DEVICE_CAMERAS[("mici", "os04c10")]
CAMERAS = {FAR: RoadCamera(COMMA.narrow_road, (0.0, 0.0, 0.0), CAMERA_M), WIDE: RoadCamera(COMMA.wide_road, (0.0, 0.0, 0.0), CAMERA_M)}


def see(d, y=0.0, cls="vehicle", view=FAR):
  """A box in the view, and the place that the car's own geometry makes of it."""
  far = d + (OVERHANG_M if cls == "vehicle" else 0.0)
  width, height, coco = (1.8, 1.66, 2) if cls == "vehicle" else (0.6, 1.75, 0)
  corners = (-y - width / 2, CAMERA_M - height, -y + width / 2, CAMERA_M)

  def box(focal, cx, cy):
    return tuple(c + focal * m / far for c, m in zip((cx, cy, cx, cy), corners, strict=True))
  config = CAMERAS[view].config
  det = Detection(cls, 0.9, box(view.focal, VIEW_W / 2, view.rows_above_horizon), coco)
  return det, CAMERAS[view].locate(det, box(config.focal_length, config.width / 2, config.height / 2))


def drive(v_ego, v_lead, d0=40.0, frames=12, views=(FAR, WIDE), y0=0.0, v_lat=0.0, cls="vehicle"):
  tracker = ObjectTracker()
  tracks = []
  for i in range(frames):
    t, view = i * DT, views[i % len(views)]
    tracks = tracker.update([see(d0 + (v_lead - v_ego) * t, y0 + v_lat * t, cls, view)], DT, v_ego, view.name)
  return tracks


class FakePubMaster:
  def send(self, service, msg):
    self.service, self.msg = service, msg


@pytest.mark.parametrize("views", [(FAR,), (FAR, WIDE)], ids=["one view", "alternating views"])
@pytest.mark.parametrize("v_lead", [0.0, 10.0, 18.0, 20.0, 24.0])
def test_lead_speed(v_lead, views):
  """detectord alternates views. Dividing by one frame of dt made a lead at 10 m/s look parked."""
  tracks = drive(20.0, v_lead, views=views)
  assert {t.view for t in tracks} == {v.name for v in views}
  assert [t.v_lead for t in tracks] == pytest.approx([v_lead] * len(views), abs=0.2)


def test_crossing_pedestrian_moves_left():
  tracks = drive(0.0, 0.0, d0=12.0, frames=9, y0=-1.0, v_lat=1.4, cls="pedestrian")
  assert [t.v_lat for t in tracks] == pytest.approx([1.4, 1.4], abs=0.1)


def test_tracks_keep_their_identity_and_class():
  tracker = ObjectTracker()
  first = tracker.update([see(30.0, 0.0), see(20.0, 3.5)], DT, 10.0)
  ids = [t.track_id for t in first]
  again = tracker.update([see(19.9, 3.5), see(29.9, 0.0)], DT, 10.0)
  assert [t.track_id for t in again] == ids
  car_box = see(30.0)[0].box
  changed = tracker.update([(Detection("cyclist", 0.9, car_box), Position(30.0, 0.0, 1.0, 0.1))], DT, 10.0)
  assert {t.cls for t in changed} == {"vehicle", "cyclist"}


def test_lost_tracks_expire():
  tracker = ObjectTracker()
  tracker.update([see(30.0)], DT, 10.0)
  sizes = [len(tracker.update([], DT, 10.0)) for _ in range(5)]
  assert sizes == [1, 1, 1, 1, 0]


def test_tracks_expire_when_their_view_dies():
  tracker = ObjectTracker()
  tracker.update([see(30.0, view=WIDE)], DT, 10.0, "wide")
  for _ in range(11):
    tracks = tracker.update([], DT, 10.0, "far")
  assert tracks == []


def test_a_car_seen_again_keeps_its_track():
  tracker = ObjectTracker()
  first = tracker.update([see(30.0)], DT, 10.0)[0]
  for _ in range(3):  # each time lost for four frames, one fewer than it takes to forget it
    for _ in range(4):
      tracker.update([], DT, 10.0)
    tracks = tracker.update([see(30.0)], DT, 10.0)
    assert [t.track_id for t in tracks] == [first.track_id]
  assert tracks[0].v_lead == pytest.approx(10.0, abs=0.2), "the gap must not turn into speed"


def test_new_objects_get_new_ids():
  tracker = ObjectTracker()
  tracker.update([see(30.0)], DT, 10.0)
  tracker.update([see(30.0), see(20.0, 5.0)], DT, 10.0)
  tracks = tracker.update([see(30.0), see(20.0, 5.0), see(20.0, -5.0)], DT, 10.0)
  assert len({t.track_id for t in tracks}) == 3


def test_a_new_track_makes_no_claim_about_speed():
  """Braking for a first sighting would be braking on a guess, so it counts as moving along with the car."""
  track = ObjectTracker().update([see(30.0)], DT, 15.0)[0]
  assert (track.v_lead, track.v_lat, track.age, track.misses) == (15.0, 0.0, 1, 0)
  assert ObjectTracker().update([see(30.0)], DT, -0.1)[0].v_lead == 0.0


def test_the_closest_match_wins():
  """Two cars side by side, both overlapping the old box."""
  tracker = ObjectTracker()
  old = tracker.update([see(20.0, 0.0)], DT, 10.0)[0].track_id
  for order in (1, -1):
    tracks = tracker.update([see(20.0, 0.1), see(20.0, 0.9)][::order], DT, 10.0)
    assert next(t.y_rel for t in tracks if t.track_id == old) == pytest.approx(0.1, abs=0.05)


@pytest.mark.parametrize("shift, same", [(0.5, True), (1.4, False), (3.5, False)])
def test_a_box_that_barely_overlaps_is_another_object(shift, same):
  tracker = ObjectTracker()
  tracker.update([see(20.0, 0.0)], DT, 10.0)
  assert len(tracker.update([see(20.0, shift)], DT, 10.0)) == (1 if same else 2)


def test_objects_apart_in_height_only_do_not_match():
  tracker, somewhere = ObjectTracker(), Position(20.0, 0.0, 1.0, 0.1)
  low, high = Detection("vehicle", 0.9, (100.0, 600.0, 200.0, 700.0)), Detection("vehicle", 0.9, (100.0, 100.0, 200.0, 200.0))
  tracker.update([(low, somewhere)], DT, 10.0)
  assert len(tracker.update([(high, somewhere)], DT, 10.0)) == 2


def test_confidence_follows_the_latest_frame():
  tracker = ObjectTracker()
  det, pos = see(30.0)
  tracker.update([(det, pos)], DT, 10.0)
  track = tracker.update([(Detection("vehicle", 0.4, det.box), pos)], DT, 10.0)[0]
  assert (track.prob, track.age) == (0.4, 2)


def test_two_frames_with_the_same_timestamp():
  tracker = ObjectTracker()
  tracker.update([see(30.0)], 0.0, 10.0)
  track = tracker.update([see(30.0)], 0.0, 10.0)[0]
  assert track.v_lat == 0.0 and 0.0 <= track.v_lead < 100.0


def test_published_tracks_reach_the_braking_overlay():
  """_publish raised on the first object it ever saw, so the daemon died as soon as it was useful."""
  pm = FakePubMaster()
  _publish(pm, True, "", 12.0, drive(15.0, 5.0) + drive(15.0, 0.0, cls="pedestrian", views=(FAR,)))
  assert pm.service == "helioraObjectTracks"
  with messaging.log.Event.from_bytes(pm.msg.to_bytes()) as event:
    out = event.helioraObjectTracks
    assert [str(getattr(t, "class")) for t in out.tracks] == ["vehicle", "vehicle", "pedestrian"]
    assert [str(t.sourceCamera) for t in out.tracks] == ["road", "wideRoad", "road"]
    leads = leads_from_object_tracks(out)
  assert [lead.kind for lead in leads] == ["vehicle", "vehicle", "pedestrian"]
  assert [lead.v_lead for lead in leads] == pytest.approx([5.0, 5.0, 0.0], abs=0.2)


def test_debris_is_reported_but_not_braked_for():
  pm = FakePubMaster()
  _publish(pm, True, "", 12.0, drive(15.0, 0.0, cls="debris", views=(FAR,)))
  out = pm.msg.helioraObjectTracks
  assert [str(getattr(t, "class")) for t in out.tracks] == ["debris"]
  assert out.tracks[0].prob >= 0.55
  assert leads_from_object_tracks(out) == []
  users = CrossingUsers()
  assert not any(users.update(out, 15.0, [], []) for _ in range(20))


def test_publishing_nothing_reports_why():
  pm = FakePubMaster()
  _publish(pm, False, "camera frame unavailable", 0.0, [])
  out = pm.msg.helioraObjectTracks
  assert (out.available, out.fallbackReason, len(out.tracks)) == (False, "camera frame unavailable", 0)
  assert leads_from_object_tracks(out) == []
