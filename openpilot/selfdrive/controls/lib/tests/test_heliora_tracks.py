"""Detector output from pixel box to published message to braking lead, with boxes drawn by a pinhole camera."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import openpilot.cereal.messaging as messaging
from openpilot.selfdrive.controls.lib.heliora_detector import detectord
from openpilot.selfdrive.controls.lib.heliora_detector.detectord import _frame_to_bgr, _publish
from openpilot.selfdrive.controls.lib.heliora_detector.geometry import ROAD_FOV_DEG, WIDE_FOV_DEG, box_to_range_bearing, focal_px
from openpilot.selfdrive.controls.lib.heliora_detector.tracker import ObjectTracker
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import Detection
from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import leads_from_object_tracks

W, H, CAMERA_M, DT = 1928, 1208, 1.22, 0.1
FOV = {"road": ROAD_FOV_DEG, "wideRoad": WIDE_FOV_DEG}


def see(d, y=0.0, cls="vehicle", cam="road"):
  f = focal_px(W, FOV[cam])
  width, height = (1.8, 1.7) if cls == "vehicle" else (0.6, 1.75)
  box = (W / 2 - (y + width / 2) * f / d, H / 2 + (CAMERA_M - height) * f / d, W / 2 - (y - width / 2) * f / d, H / 2 + CAMERA_M * f / d)
  return (Detection(cls, 0.9, box), *box_to_range_bearing(box, W, H, FOV[cam], CAMERA_M, 0.0))


def drive(v_ego, v_lead, d0=40.0, frames=12, cams=("road", "wideRoad"), y0=0.0, v_lat=0.0, cls="vehicle"):
  tracker = ObjectTracker()
  tracks = []
  for i in range(frames):
    t, cam = i * DT, cams[i % len(cams)]
    tracks = tracker.update([see(d0 + (v_lead - v_ego) * t, y0 + v_lat * t, cls, cam)], DT, v_ego, cam)
  return tracks


class FakePubMaster:
  def send(self, service, msg):
    self.service, self.msg = service, msg


@pytest.mark.parametrize("cams", [("road",), ("road", "wideRoad")], ids=["one camera", "alternating cameras"])
@pytest.mark.parametrize("v_lead", [0.0, 10.0, 18.0, 20.0, 24.0])
def test_lead_speed(v_lead, cams):
  """detectord alternates cameras. Dividing by one frame of dt made a lead at 10 m/s look parked."""
  tracks = drive(20.0, v_lead, cams=cams)
  assert {t.source_camera for t in tracks} == set(cams)
  assert [t.v_lead for t in tracks] == pytest.approx([v_lead] * len(cams), abs=0.2)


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
  changed = tracker.update([(Detection("cyclist", 0.9, car_box), 30.0, 0.0)], DT, 10.0)
  assert {t.cls for t in changed} == {"vehicle", "cyclist"}


def test_lost_tracks_expire():
  tracker = ObjectTracker()
  tracker.update([see(30.0)], DT, 10.0)
  sizes = [len(tracker.update([], DT, 10.0)) for _ in range(5)]
  assert sizes == [1, 1, 1, 1, 0]


def test_tracks_expire_when_their_camera_dies():
  tracker = ObjectTracker()
  tracker.update([see(30.0, cam="wideRoad")], DT, 10.0, "wideRoad")
  for _ in range(11):
    tracks = tracker.update([], DT, 10.0, "road")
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
  tracker = ObjectTracker()
  low, high = Detection("vehicle", 0.9, (100.0, 600.0, 200.0, 700.0)), Detection("vehicle", 0.9, (100.0, 100.0, 200.0, 200.0))
  tracker.update([(low, 20.0, 0.0)], DT, 10.0)
  assert len(tracker.update([(high, 20.0, 0.0)], DT, 10.0)) == 2


def test_confidence_follows_the_latest_frame():
  tracker = ObjectTracker()
  det, d, y = see(30.0)
  tracker.update([(det, d, y)], DT, 10.0)
  track = tracker.update([(Detection("vehicle", 0.4, det.box), d, y)], DT, 10.0)[0]
  assert (track.prob, track.age) == (0.4, 2)


def test_two_frames_with_the_same_timestamp():
  tracker = ObjectTracker()
  tracker.update([see(30.0)], 0.0, 10.0)
  track = tracker.update([see(30.0)], 0.0, 10.0)[0]
  assert track.v_lat == 0.0 and 0.0 <= track.v_lead < 100.0


def test_published_tracks_reach_the_braking_overlay():
  """_publish raised on the first object it ever saw, so the daemon died as soon as it was useful."""
  pm = FakePubMaster()
  _publish(pm, True, "", 12.0, drive(15.0, 5.0) + drive(15.0, 0.0, cls="pedestrian", cams=("road",)), "yolox-nano")
  assert pm.service == "helioraObjectTracks"
  with messaging.log.Event.from_bytes(pm.msg.to_bytes()) as event:
    out = event.helioraObjectTracks
    assert [str(getattr(t, "class")) for t in out.tracks] == ["vehicle", "vehicle", "pedestrian"]
    assert [str(t.sourceCamera) for t in out.tracks] == ["road", "wideRoad", "road"]
    leads = leads_from_object_tracks(out)
  assert [lead.kind for lead in leads] == ["vehicle", "vehicle", "pedestrian"]
  assert [lead.v_lead for lead in leads] == pytest.approx([5.0, 5.0, 0.0], abs=0.2)


def test_publishing_nothing_reports_why():
  pm = FakePubMaster()
  _publish(pm, False, "camera frame unavailable", 0.0, [], "yolox-nano")
  out = pm.msg.helioraObjectTracks
  assert (out.available, out.fallbackReason, len(out.tracks)) == (False, "camera frame unavailable", 0)
  assert leads_from_object_tracks(out) == []


def nv12(y, u, v, w=8, h=4):
  return np.concatenate([np.full(w * h, y, np.uint8), np.tile(np.array([u, v], np.uint8), w * h // 4)]).tobytes()


@pytest.mark.parametrize("yuv, bgr", [
  ((255, 128, 128), (255, 255, 255)), ((0, 128, 128), (0, 0, 0)), ((76, 85, 255), (0, 0, 254)), ((29, 255, 107), (254, 0, 0)),
])
def test_camera_colors(yuv, bgr):
  frame = _frame_to_bgr(nv12(*yuv), 8, 4)
  assert frame is not None
  assert frame.shape == (4, 8, 3)
  assert np.abs(frame.astype(int) - np.array(bgr)).max() <= 3


def test_bad_frames_are_dropped():
  assert _frame_to_bgr(None, 8, 4) is None
  assert _frame_to_bgr(b"", 0, 0) is None
  assert _frame_to_bgr(b"123", 8, 4) is None


class Stop(Exception):
  pass


def run_daemon(monkeypatch, frames, params, available=True, camera="ok"):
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
    width, height = W, H

    def __init__(self, _, stream, __):
      self.cam = stream

    def is_connected(self):
      return True

    def recv(self):
      if camera == "raises":
        raise RuntimeError("camerad gone")
      current[0] = self.cam
      return SimpleNamespace(data=b"") if camera == "ok" else None

  class Model:
    fallback_reason = "weights missing"

    def __init__(self):
      self.available = available

    def infer(self, _):
      return [see(40.0 - 10.0 * (clock[0] - 100.0), cam=current[0])[0]]

  current = ["road"]
  data = {"carState": SimpleNamespace(vEgo=20.0), "extrinsicsCalibration": SimpleNamespace(height=[CAMERA_M], rpyCalib=[0.0, 0.0, 0.0])}
  sm = MagicMock(seen=dict.fromkeys(data, True))
  sm.__getitem__.side_effect = data.__getitem__
  monkeypatch.setattr(detectord, "config_realtime_process", lambda *_: None)
  monkeypatch.setattr(detectord, "Params", lambda: SimpleNamespace(get_bool=lambda k: k in params))
  monkeypatch.setattr(detectord.messaging, "PubMaster", lambda _: SimpleNamespace(send=lambda _, m: sent.append(m.helioraObjectTracks)))
  monkeypatch.setattr(detectord.messaging, "SubMaster", lambda _: sm)
  monkeypatch.setattr(detectord, "Ratekeeper", Rate)
  monkeypatch.setattr(detectord, "YoloxNano", Model)
  monkeypatch.setattr(detectord, "time", SimpleNamespace(monotonic=lambda: clock[0]))
  monkeypatch.setattr(detectord, "_frame_to_bgr", lambda *_: np.zeros((1, 1, 3), np.uint8))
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
  assert sorted(str(t.sourceCamera) for t in last.tracks) == ["road", "wideRoad"]
  assert [t.vLead for t in last.tracks] == pytest.approx([10.0, 10.0], abs=0.3)
  assert min(t.dRel for t in last.tracks) == pytest.approx(29.0, abs=0.3)


@pytest.mark.parametrize("kw, reason", [
  ({"params": set()}, "off"), ({"available": False}, "weights missing"), ({"camera": "none"}, "camera frame unavailable"),
  ({"camera": "raises"}, "camera frame unavailable"),
])
def test_daemon_stays_alive_and_says_why_it_is_blind(monkeypatch, kw, reason):
  sent = run_daemon(monkeypatch, 5, **({"params": {"HelioraObjectDetector"}} | kw))
  assert len(sent) == 5
  assert all(not m.available and reason in m.fallbackReason and len(m.tracks) == 0 for m in sent)
