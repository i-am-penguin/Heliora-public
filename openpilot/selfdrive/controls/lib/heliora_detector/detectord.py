#!/usr/bin/env python3
"""On-device Heliora detector daemon.

Runs YOLOX-Nano (Apache-2.0) on parts of the comma's road and wide cameras (views.py), estimates
distance/velocity with camera geometry, and publishes helioraObjectTracks.

If the model, runtime, or cameras are missing, the daemon stays alive and
publishes available=false so the longitudinal overlay falls back to
radarState / modelV2 vehicle leads only.
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper, config_realtime_process, Priority
from openpilot.common.swaglog import cloudlog
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.selfdrive.controls.lib.heliora_detector.cones import CONE_MODEL_NAME, ConeNet
from openpilot.selfdrive.controls.lib.heliora_detector.geometry import Position, RoadCamera
from openpilot.selfdrive.controls.lib.heliora_detector.tracker import ObjectTracker, Track
from openpilot.selfdrive.controls.lib.heliora_detector.views import FAR, NEAR, WIDE, cut_off, cut_view, view_for_turn
from openpilot.selfdrive.controls.lib.heliora_detector.yolox import Detection, ObjectNet
from openpilot.selfdrive.heliora.stop_signs import SeenSign, locate_signs

CLASS_TO_CAPNP = {"pedestrian": "pedestrian", "cyclist": "cyclist", "vehicle": "vehicle", "animal": "animal", "debris": "debris", "cone": "cone"}
MODEL_NAME = "heliora-objects-yolox-nano"
PEOPLE_FIRST_M, PEOPLE_FIRST_SIDE_M = 40.0, 6.0
CONE_IDS = 1 << 24  # track ids from here on are cones


def _try_vision_client():
  try:
    from msgq.visionipc import VisionIpcClient
    from openpilot.cereal.visionipc import VisionStreamType
    return VisionIpcClient, VisionStreamType
  except Exception:
    return None, None


def _is_on(params, key: str) -> bool:
  try:
    return params.get_bool(key)
  except Exception:  # prebuilt params library from before this option
    return False


def mounted_camera(sm, wide: bool) -> RoadCamera | None:
  """The camera with its real lens and mounting, once the calibration is known."""
  if not (sm.seen["extrinsicsCalibration"] and sm.seen["deviceState"] and sm.seen["narrowRoadCameraState"]):
    return None
  calib = sm["extrinsicsCalibration"]
  if len(calib.rpyCalib) != 3 or not len(calib.height):
    return None
  cameras = DEVICE_CAMERAS[(str(sm["deviceState"].deviceType), str(sm["narrowRoadCameraState"].sensor))]
  if not wide:
    return RoadCamera(cameras.narrow_road, tuple(calib.rpyCalib), calib.height[0])
  from_device = tuple(calib.wideFromDeviceEuler) if len(calib.wideFromDeviceEuler) == 3 else (0.0, 0.0, 0.0)
  return RoadCamera(cameras.wide_road, tuple(calib.rpyCalib), calib.height[0], from_device)


def _publish(pm, available: bool, reason: str, inference_ms: float, tracks, frame_age_ms: float = 0.0,
             stop_signs: Sequence[SeenSign] = (), model_name: str = MODEL_NAME) -> None:
  msg = messaging.new_message("helioraObjectTracks")
  out = msg.helioraObjectTracks
  out.available = bool(available)
  out.modelName = model_name
  out.modelLicense = "Apache-2.0"
  out.inferenceMs = float(inference_ms)
  out.fallbackReason = reason
  out.frameAgeMs = float(frame_age_ms)
  out.init("tracks", len(tracks))
  for i, tr in enumerate(tracks):
    t = out.tracks[i]
    t.trackId = int(tr.track_id)
    setattr(t, "class", CLASS_TO_CAPNP.get(tr.cls, "unknown"))  # a Python keyword, and capnp has no class_ alias
    t.dRel = float(tr.d_rel)
    t.yRel = float(tr.y_rel)
    t.vLead = float(tr.v_lead)
    t.vLat = float(tr.v_lat)
    t.dRelStd = float(tr.d_rel_std)
    t.yRelStd = float(tr.y_rel_std)
    t.prob = float(tr.prob)
    t.sourceCamera = WIDE.camera if tr.view == WIDE.name else "road"
    t.occluded = False
  out.stopSigns = [asdict(s) for s in stop_signs]
  pm.send("helioraObjectTracks", msg)


def cones_can_look(cones: ConeNet, tracks: list[Track]) -> bool:
  """Cones wait while somebody is near the road ahead: a look at them takes longer than one at people."""
  return cones.due() and not any(tr.cls in ("pedestrian", "cyclist", "animal") and tr.d_rel < PEOPLE_FIRST_M and abs(tr.y_rel) < PEOPLE_FIRST_SIDE_M
                                 for tr in tracks)


def cone_tracks(found: list[tuple[Detection, Position]], view: str, first_id: int) -> list[Track]:
  """One look at the cones. Each box gets an id of its own, because they stand still: the planner puts them on its map by itself."""
  return [Track(first_id + i, det.cls, pos.ahead, pos.left, 0.0, 0.0, det.prob, det.box, view=view, d_rel_std=pos.ahead_std, y_rel_std=pos.left_std)
          for i, (det, pos) in enumerate(found)]


def main() -> None:
  config_realtime_process(6, Priority.CTRL_LOW)
  params = Params()
  pm = messaging.PubMaster(["helioraObjectTracks"])
  sm = messaging.SubMaster(["carState", "extrinsicsCalibration", "deviceState", "narrowRoadCameraState"])
  model: ObjectNet | None = None
  tracker = ObjectTracker()
  cones: ConeNet | None = None
  next_cone = CONE_IDS
  VisionIpcClient, VisionStreamType = _try_vision_client()
  clients = {}
  if VisionIpcClient is not None:
    try:
      clients["road"] = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
      clients["wideRoad"] = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, True)
    except Exception as exc:
      cloudlog.warning(f"heliora detectord VisionIPC unavailable: {exc}")
      clients = {}

  rk = Ratekeeper(20.0, print_delay_threshold=None)
  last_t = time.monotonic()
  frame_count = 0

  while True:
    sm.update(0)
    objects = _is_on(params, "HelioraObjectDetector") or _is_on(params, "HelioraLongitudinalSafety")
    if not objects and not _is_on(params, "HelioraStopSigns"):
      _publish(pm, False, "HelioraObjectDetector/HelioraLongitudinalSafety/HelioraStopSigns off", 0.0, [])
      rk.keep_time()
      continue

    if model is None:  # only now, so that it takes no memory while the option is off
      model = ObjectNet()
    if objects and cones is None:
      cones = ConeNet()
    if not model.available:
      _publish(pm, False, model.fallback_reason or "detector unavailable", 0.0, [])
      rk.keep_time()
      continue

    look_for_cones = objects and not model.due() and cones is not None and cones.available and cones_can_look(cones, tracker.tracks)
    if not look_for_cones and not model.due():
      if model.paused_for:
        _publish(pm, False, f"paused: {model.paused_for}", 0.0, [])
      rk.keep_time()
      continue

    v_ego = float(sm["carState"].vEgo) if sm.seen["carState"] else 0.0
    if look_for_cones:
      view = cones.next_view(v_ego)
    else:
      # Stop signs are far away, where the wide camera can't read them
      view = view_for_turn(frame_count, v_ego) if objects else (FAR, NEAR)[frame_count % 2]
      frame_count += 1
    camera = mounted_camera(sm, view is WIDE)
    if camera is None:
      _publish(pm, False, "not calibrated", 0.0, [])
      rk.keep_time()
      continue

    client = clients.get(view.camera)
    buf = None
    frame_ms = 0.0
    if client is not None:
      try:
        if not client.is_connected():
          client.connect(True)
        buf = client.recv()
        frame_ms = client.timestamp_eof / 1e6
      except Exception as exc:
        cloudlog.warning(f"heliora detectord camera {view.camera} failed: {exc}")

    if buf is None:
      _publish(pm, False, "camera frame unavailable", 0.0, [])
      rk.keep_time()
      continue

    t0 = time.monotonic()
    cut = cut_view(buf, view, camera.horizon, camera.config.focal_length)
    if look_for_cones:
      found = [(det, camera.locate(det, cut.to_frame(det.box))) for det in cones.find(cut.image, view) if not cut_off(view, det.box)]
      now = time.monotonic()
      tracks = tracker.tracks + cone_tracks(found, view.name, next_cone)
      next_cone = CONE_IDS + (next_cone - CONE_IDS + len(found)) % CONE_IDS
      _publish(pm, True, "", (now - t0) * 1000.0, tracks, now * 1000.0 - frame_ms, model_name=CONE_MODEL_NAME)
      rk.keep_time()
      continue

    seen, signs = model.look(cut.image)
    stop_signs = locate_signs(camera, cut, signs)
    # Only the options for people and vehicles may make the planner act on tracks
    found = [(det, camera.locate(det, cut.to_frame(det.box))) for det in seen
             if not cut_off(view, det.box) and not camera.painted(det, cut.to_frame(det.box))] if objects else []
    now = time.monotonic()
    dt = max(0.05, now - last_t)
    last_t = now
    tracks = tracker.update(found, dt, v_ego, view.name)
    _publish(pm, True, "", (now - t0) * 1000.0, tracks, now * 1000.0 - frame_ms, stop_signs)
    rk.keep_time()


if __name__ == "__main__":
  main()
