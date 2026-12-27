"""Unit tests for side detector decode, 3D tracks, occupancy, cut-in, rear-cross, and fallback."""
from __future__ import annotations

import unittest

import math
import numpy as np

from openpilot.selfdrive.modeld.lateral_offset import LaneGeometry
from openpilot.system.heliora_multicam.detector import decode_yolox, nms, postprocess, preprocess_bgr
from openpilot.system.heliora_multicam.fusion import MultiCamFusionEngine
from openpilot.system.heliora_multicam.ipc import perception_from_bytes, perception_to_bytes
from openpilot.system.heliora_multicam.perception import RawBBoxDetection, SideVehicleTracker
from openpilot.system.heliora_multicam.planning import (
  compute_planning_cues,
  detect_cut_in,
  detect_rear_cross,
  merge_cutin_lead,
)
from openpilot.system.heliora_multicam.calibration import MultiCamCalibrationBank
from openpilot.system.heliora_multicam.runtime import SidePerceptionRuntime
from tools.heliora_side_det.render import Actor3D, render_camera
from tools.heliora_tapbox.cameras import TeslaCameraId
from tools.heliora_tapbox.protocol import PerceptionPacket, SideVehicleTrack, encode_perception_packet

class TestSideFusion(unittest.TestCase):
  def _lanes(self) -> LaneGeometry:
    return LaneGeometry(-1.825, 0.95, 1.825, 0.95, -5.0, 0.2, 5.0, 0.2)


  def test_yolox_decode_and_nms_shapes(self):
    blob, scale = preprocess_bgr(np.zeros((400, 640, 3), dtype=np.uint8))
    assert blob.shape == (1, 3, 416, 416)
    assert 0.5 < scale < 0.8
    raw = np.zeros((1, 3549, 85), dtype=np.float32)
    decoded = decode_yolox(raw)
    assert decoded.shape == (3549, 85)
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = nms(boxes, scores, 0.45)
    assert 0 in keep and 2 in keep
    assert 1 not in keep


  def test_postprocess_maps_coco_vehicle_motorcycle_person(self):
    pred = np.zeros((1, 3549, 85), dtype=np.float32)
    # Strong car at first anchor after decode; set raw so decode produces a box
    pred[0, 0, 0] = 0.0
    pred[0, 0, 1] = 0.0
    pred[0, 0, 2] = math.log(8.0)
    pred[0, 0, 3] = math.log(8.0)
    pred[0, 0, 4] = 0.95
    pred[0, 0, 5 + 2] = 0.95  # COCO car
    dets = postprocess(pred, scale=1.0, orig_w=416, orig_h=416, cam_id=2, conf_thr=0.2)
    assert dets
    assert dets[0].cls_name == "vehicle"
    assert dets[0].cam_id == 2


  def test_tracker_emits_3d_velocity_and_class(self):
    bank = MultiCamCalibrationBank()
    cal = bank.get(TeslaCameraId.PILLAR_LEFT)
    tracker = SideVehicleTracker()
    tracks = ()
    for i, y_iso in enumerate([3.6, 3.4, 3.2, 3.0]):
      uv = cal.ground_to_pixel(3.0, y_iso, 0.0)
      assert uv is not None
      det = RawBBoxDetection(int(TeslaCameraId.PILLAR_LEFT), uv[0] - 18, uv[1] - 36, uv[0] + 18, uv[1], 0.92, "motorcycle")
      tracks = tracker.update([det], bank, now_s=1.0 + i * 0.1)
    assert len(tracks) == 1
    tr = tracks[0]
    assert tr.cls_name == "motorcycle"
    assert math.isfinite(tr.x_m) and math.isfinite(tr.y_m)
    assert tr.lateral_closing_mps > 0.05


  def test_renderer_projects_actor_into_pillar_view(self):
    view = render_camera(
      TeslaCameraId.PILLAR_LEFT,
      [Actor3D("vehicle", 4.0, 3.5, color=(40, 40, 190))],
      rng=np.random.default_rng(0),
    )
    assert view.image.shape == (400, 640, 3)
    assert view.boxes, "adjacent vehicle should project into left pillar camera"
    x1, y1, x2, y2, cls = view.boxes[0]
    assert cls == "vehicle" and x2 > x1 and y2 > y1


  def test_occupancy_cutin_and_rear_cross_cues(self):
    occ = SideVehicleTrack(1, "left", 1.1, -1.0, 0.0, 0.0, 0.9, 2, cls_name="vehicle", x_m=-1.0, y_m=3.1)
    cut = SideVehicleTrack(
      2, "right", 1.6, 14.0, -1.0, 0.45, 0.88, 3,
      cls_name="vehicle", x_m=14.0, y_m=-3.4, vx_mps=-1.0, vy_mps=0.55,
    )
    rear = SideVehicleTrack(
      3, "rear_center", 0.4, -3.5, 0.2, 0.1, 0.8, 6,
      cls_name="pedestrian", x_m=-3.5, y_m=0.4, vx_mps=0.1, vy_mps=0.8,
    )
    cues = compute_planning_cues((occ, cut, rear), v_ego_mps=22.0)
    assert cues.left_occupied
    assert cues.cut_in.present
    assert cues.cut_in.d_rel_m < 14.0
    assert cues.rear_cross_active

    far = SideVehicleTrack(4, "left", 2.4, 20.0, 0.0, 0.0, 0.9, 2, y_m=4.3, vy_mps=0.0)
    assert not detect_cut_in((far,), 20.0).present
    assert detect_rear_cross((far,))[0] is False


  def test_cutin_lead_never_relaxes_closer_stock_lead(self):
    cut = detect_cut_in((
      SideVehicleTrack(2, "left", 1.4, 12.0, 0.0, 0.5, 0.9, 2, x_m=12.0, y_m=3.3, vy_mps=-0.6),
    ), 25.0)
    assert cut.present
    stock = type("L", (), {"present": True, "dRel": 8.0})()
    assert merge_cutin_lead(stock, None, cut) is None
    injected = merge_cutin_lead(type("L", (), {"present": True, "dRel": 40.0})(), None, cut)
    assert injected is not None and math.isclose(injected.dRel, cut.d_rel_m, abs_tol=1e-6)


  def test_fusion_cutin_and_stock_fallback(self):
    eng = MultiCamFusionEngine()
    lanes = self._lanes()
    pkt = PerceptionPacket(
      seq_id=1, capture_ts_ns=1,
      vehicles=(SideVehicleTrack(
        2, "left", 1.5, 11.0, 0.2, 0.5, 0.9, 2,
        cls_name="vehicle", x_m=11.0, y_m=3.4, vy_mps=-0.6,
      ),),
    )
    out = eng.fuse(enabled=True, comma_lanes=lanes, can_left_bsm=False, can_right_bsm=False,
                   perception=pkt, perception_age_ms=20.0, v_ego_mps=24.0)
    assert out.multicam_active
    assert out.cut_in.present

    off = eng.fuse(enabled=False, comma_lanes=lanes, can_left_bsm=True, can_right_bsm=False,
                   perception=pkt, perception_age_ms=20.0)
    assert not off.multicam_active
    assert off.left_lane_change_blocked
    assert not off.cut_in.present


  def test_perception_ipc_roundtrip(self):
    pkt = PerceptionPacket(
      seq_id=3, capture_ts_ns=99,
      vehicles=(SideVehicleTrack(1, "right", 0.9, -2.0, 1.0, 0.2, 0.8, 5, cls_name="motorcycle", y_m=-2.8),),
    )
    raw = perception_to_bytes(pkt)
    back = perception_from_bytes(raw)
    assert back is not None
    assert back.vehicles[0].cls_name == "motorcycle"
    assert encode_perception_packet(pkt) == raw


  def test_runtime_uses_injected_detections_without_model(self):
    rt = SidePerceptionRuntime()
    bank = MultiCamCalibrationBank()
    cal = bank.get(TeslaCameraId.REAR)
    uv = cal.ground_to_pixel(-10.0, 0.2, 0.0)
    assert uv is not None
    det = RawBBoxDetection(int(TeslaCameraId.REAR), uv[0] - 20, uv[1] - 30, uv[0] + 20, uv[1], 0.9, "vehicle")
    pkt = rt.process_images({}, now_s=2.0, detections=[det])
    assert len(pkt.vehicles) == 1
    assert pkt.vehicles[0].longitudinal_m < -5.0
