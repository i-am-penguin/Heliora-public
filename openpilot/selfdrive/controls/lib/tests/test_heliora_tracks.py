"""Detector output from pixel box to published message to braking lead, with boxes drawn by a pinhole camera."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import openpilot.cereal.messaging as messaging
from openpilot.selfdrive.controls.plannerd import new_signs
from openpilot.selfdrive.controls.lib.crossing_users import CrossingUsers
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.selfdrive.controls.lib.heliora_detector import detectord
from openpilot.selfdrive.controls.lib.heliora_detector.detectord import _publish
from openpilot.selfdrive.controls.lib.heliora_detector.geometry import OVERHANG_M, Position, RoadCamera
from openpilot.selfdrive.controls.lib.heliora_detector.tracker import ObjectTracker
from openpilot.selfdrive.controls.lib.heliora_detector.views import FAR, NEAR, VIEW_W, WIDE, cut_view
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import Detection
from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import leads_from_object_tracks

CAMERA_M, DT = 1.22, 0.1
COMMA = DEVICE_CAMERAS[("mici", "os04c10")]
CAMERAS = dict.fromkeys((FAR, NEAR), RoadCamera(COMMA.narrow_road, (0.0, 0.0, 0.0), CAMERA_M))
CAMERAS[WIDE] = RoadCamera(COMMA.wide_road, (0.0, 0.0, 0.0), CAMERA_M)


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


def test_debris_is_nobody_who_may_step_into_our_way():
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


class Stop(Exception):
  pass


def run_daemon(monkeypatch, frames, params, available=True, camera="ok", cones=False):
  """The real detectord main loop with a fake camera, model, clock and bus. The car ahead drives 10 m/s slower."""
  sent, clock = [], [100.0]

  class Rate:
    def __init__(self, *_, **__):
      self.n = 0

    def keep_time(self):
      self.n += 1
      clock[0] += DT
      if self.n >= frames:
        raise Stop

  class Client:
    timestamp_eof = 99.95e9

    def __init__(self, *_):
      pass

    def is_connected(self):
      return True

    def recv(self):
      if camera == "raises":
        raise RuntimeError("camerad gone")
      w, h = COMMA.narrow_road.width, COMMA.narrow_road.height
      return SimpleNamespace(data=bytes(w * h * 3 // 2), width=w, height=h, stride=w, uv_offset=w * h) if camera == "ok" else None

  class Model:
    fallback_reason = "weights missing"

    def __init__(self):
      self.available = available

    paused_for = ""

    def due(self):
      return not cones or round((clock[0] - 100.0) / DT) % 2 == 0

    def look(self, _):
      sign = Detection("stop_sign", 0.8, (300.0, 100.0, 320.0, 120.0), 11)
      return [see(40.0 - 10.0 * (clock[0] - 100.0), view=current[0])[0]], [sign]

  class Cones:
    available = cones

    def due(self):
      return True

    def next_view(self, _v_ego):
      return FAR

    def find(self, _image, view):
      return [see(30.0, 2.0, "cone", view)[0]]

  def cut(buf, view, *args):
    current[0] = view
    return cut_view(buf, view, *args)

  current = [FAR]
  data = {"carState": SimpleNamespace(vEgo=20.0), "extrinsicsCalibration": SimpleNamespace(height=[CAMERA_M], rpyCalib=[0.0, 0.0, 0.0], wideFromDeviceEuler=[]),
          "deviceState": SimpleNamespace(deviceType="mici"), "narrowRoadCameraState": SimpleNamespace(sensor="os04c10")}
  sm = MagicMock(seen=dict.fromkeys(data, True))
  sm.__getitem__.side_effect = data.__getitem__
  monkeypatch.setattr(detectord, "config_realtime_process", lambda *_: None)
  monkeypatch.setattr(detectord, "Params", lambda: SimpleNamespace(get_bool=lambda k: k in params))
  monkeypatch.setattr(detectord.messaging, "PubMaster", lambda _: SimpleNamespace(send=lambda _, m: sent.append(m.helioraObjectTracks)))
  monkeypatch.setattr(detectord.messaging, "SubMaster", lambda _: sm)
  monkeypatch.setattr(detectord, "Ratekeeper", Rate)
  monkeypatch.setattr(detectord, "ObjectNet", Model)
  monkeypatch.setattr(detectord, "ConeNet", Cones)
  monkeypatch.setattr(detectord, "time", SimpleNamespace(monotonic=lambda: clock[0]))
  monkeypatch.setattr(detectord, "cut_view", cut)
  streams = SimpleNamespace(VISION_STREAM_NARROW_ROAD="road", VISION_STREAM_WIDE_ROAD="wideRoad")
  monkeypatch.setattr(detectord, "_try_vision_client", lambda: (Client, streams))
  with pytest.raises(Stop):
    detectord.main()
  return sent


@pytest.mark.parametrize("switch", ["HelioraObjectDetector", "HelioraLongitudinalSafety"])
def test_daemon_tracks_a_lead(monkeypatch, switch):
  sent = run_daemon(monkeypatch, 12, {switch})
  assert len(sent) == 12 and all(m.available for m in sent)
  last = sent[-1]
  assert sorted(str(t.sourceCamera) for t in last.tracks) == ["road", "road", "wideRoad"]  # far, near and wide
  assert [t.vLead for t in last.tracks] == pytest.approx([10.0] * 3, abs=0.3)
  assert min(t.dRel for t in last.tracks) == pytest.approx(29.0, abs=0.3)


def test_daemon_looks_for_cones_in_between(monkeypatch):
  sent = run_daemon(monkeypatch, 12, {"HelioraObjectDetector"}, cones=True)
  assert all(m.available for m in sent)
  seen = [[str(getattr(t, "class")) for t in m.tracks].count("cone") for m in sent]
  assert seen == [0, 1] * 6
  found = [t for m in sent for t in m.tracks if str(getattr(t, "class")) == "cone"]
  assert len({t.trackId for t in found}) == 6
  # a look for cones must not count as one that found no stop sign
  signs = [new_signs(MagicMock(updated={"helioraObjectTracks": True}, logMonoTime={"modelV2": 0, "helioraObjectTracks": 0},
                               __getitem__=lambda _self, _key, m=m: m))[0] for m in sent[:2]]
  assert signs[0] is not None and len(signs[0]) == 1 and signs[1] is None
  assert all(t.vLead == 0.0 and t.prob >= 0.55 for t in found)
  assert leads_from_object_tracks(sent[1]) == leads_from_object_tracks(sent[0])


def test_daemon_reports_only_signs_for_the_stop_sign_option(monkeypatch):
  sent = run_daemon(monkeypatch, 12, {"HelioraStopSigns"})
  assert all(m.available and len(m.tracks) == 0 and len(m.stopSigns) == 1 for m in sent)
  assert sent[0].stopSigns[0].aspect == pytest.approx(1.0)
  assert sent[0].stopSigns[0].distance > 5.0


@pytest.mark.parametrize("kw, reason", [
  ({"params": set()}, "off"), ({"available": False}, "weights missing"), ({"camera": "none"}, "camera frame unavailable"),
  ({"camera": "raises"}, "camera frame unavailable"),
])
def test_daemon_stays_alive_and_says_why_it_is_blind(monkeypatch, kw, reason):
  sent = run_daemon(monkeypatch, 5, **({"params": {"HelioraObjectDetector"}} | kw))
  assert len(sent) == 5
  assert all(not m.available and reason in m.fallbackReason and len(m.tracks) == 0 for m in sent)
