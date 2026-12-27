"""Unit tests for Heliora live Tesla multi-camera protocol, daemon, calibration, perception, and fusion."""
from __future__ import annotations

import unittest

import math
import pytest
import numpy as np

from openpilot.selfdrive.modeld.lateral_offset import LaneGeometry, LateralBufferController
from openpilot.system.heliora_multicam.calibration import MultiCamCalibrationBank
from openpilot.system.heliora_multicam.daemon import CameraHealthStatus, MultiCamReceiver
from openpilot.system.heliora_multicam.fusion import MultiCamFusionEngine
from openpilot.system.heliora_multicam.perception import (
  PRETRAINED_MODELS,
  RawBBoxDetection,
  SideVehicleTracker,
  build_side_lane_observation,
  detect_repeater_lane_marking_cpu,
)
from tools.heliora_tapbox.cameras import MODEL_Y_JUNIPER_HW4_CAMERAS, TeslaCameraId
from tools.heliora_tapbox.capture import CameraSource, SyntheticPatternSource
from tools.heliora_tapbox.protocol import (
  CameraHealthSummary,
  FramePacket,
  PerceptionPacket,
  PixelFormat,
  ProtocolError,
  SideLaneObservation,
  SideVehicleTrack,
  decode_frame_packet,
  decode_perception_packet,
  encode_frame_packet,
  encode_perception_packet,
)
from tools.heliora_tapbox.service import TapBoxService


# ---------------------------------------------------------------------------
# 1. Wire protocol & Tap-Box -> Daemon streaming tests
# ---------------------------------------------------------------------------

class TestMultiCam(unittest.TestCase):
  def test_frame_packet_roundtrip_and_crc_validation(self):
    pkt = FramePacket(
      cam_id=int(TeslaCameraId.REPEATER_LEFT),
      pixel_format=PixelFormat.GRAY8,
      frame_id=42,
      capture_ts_ns=1_000_000_000,
      send_ts_ns=1_005_000_000,
      width=640,
      height=400,
      payload=b"\xab\xcd" * 100,
    )
    raw = encode_frame_packet(pkt)
    decoded, consumed = decode_frame_packet(raw)
    assert consumed == len(raw)
    assert decoded == pkt

    # Corrupt payload byte -> CRC mismatch
    bad_payload = bytearray(raw)
    bad_payload[-1] ^= 0xFF
    with self.assertRaisesRegex(ProtocolError, r"payload CRC"):
      decode_frame_packet(bytes(bad_payload))

    # Corrupt header byte -> header CRC mismatch
    bad_hdr = bytearray(raw)
    bad_hdr[8] ^= 0x01
    with self.assertRaisesRegex(ProtocolError, r"header CRC"):
      decode_frame_packet(bytes(bad_hdr))

    # Truncated packet
    with self.assertRaisesRegex(ProtocolError, r"Truncated"):
      decode_frame_packet(raw[:10])


  def test_perception_packet_roundtrip_and_corruption(self):
    pkt = PerceptionPacket(
      seq_id=7,
      capture_ts_ns=2_000_000_000,
      vehicles=(
        SideVehicleTrack(
          track_id=1,
          side="left",
          lateral_gap_m=0.85,
          longitudinal_m=-1.5,
          closing_speed_mps=0.5,
          lateral_closing_mps=0.25,
          confidence=0.91,
          source_cam_id=int(TeslaCameraId.PILLAR_LEFT),
        ),
      ),
      lanes=SideLaneObservation(
        left_lane_y_m=-1.82,
        left_lane_conf=0.88,
        right_lane_y_m=1.83,
        right_lane_conf=0.90,
        lane_width_m=3.65,
        source_cam_ids=(int(TeslaCameraId.REPEATER_LEFT), int(TeslaCameraId.REPEATER_RIGHT)),
      ),
      camera_health=(
        CameraHealthSummary(cam_id=int(TeslaCameraId.REPEATER_LEFT), fps=20.0, latency_ms=12.5, dropped_frames=0, online=True),
      ),
      tapbox_temp_c=48.2,
    )
    raw = encode_perception_packet(pkt)
    decoded, consumed = decode_perception_packet(raw)
    assert consumed == len(raw)
    assert decoded == pkt

    bad = bytearray(raw)
    bad[-2] ^= 0x55
    with self.assertRaisesRegex(ProtocolError, r"CRC"):
      decode_perception_packet(bytes(bad))


  def test_tapbox_to_daemon_stream_and_garbage_resync(self):
    wire = bytearray()
    sources: dict[TeslaCameraId, CameraSource] = {
      TeslaCameraId.REPEATER_LEFT: SyntheticPatternSource(MODEL_Y_JUNIPER_HW4_CAMERAS[TeslaCameraId.REPEATER_LEFT]),
      TeslaCameraId.REPEATER_RIGHT: SyntheticPatternSource(MODEL_Y_JUNIPER_HW4_CAMERAS[TeslaCameraId.REPEATER_RIGHT]),
    }
    svc = TapBoxService(sources=sources, transport_sink=wire.extend)
    sent = svc.step()
    assert sent == 3  # 2 frames + 1 perception packet

    # Prepend garbage bytes to verify stream resync
    rx = MultiCamReceiver()
    frames, percs = rx.feed_bytes(b"NOISE_BYTES" + bytes(wire))
    assert rx.protocol_errors >= 1
    assert len(frames) == 2
    assert len(percs) == 1
    assert rx.stats[int(TeslaCameraId.REPEATER_LEFT)].status == CameraHealthStatus.ONLINE
    assert rx.stats[int(TeslaCameraId.REPEATER_RIGHT)].frames_received == 1


  # ---------------------------------------------------------------------------
  # 2. Daemon health monitoring & stale timeout tests
  # ---------------------------------------------------------------------------

  def test_daemon_health_degraded_and_stale_timeout(self):
    now_ns = 10_000_000_000  # 10 s
    rx = MultiCamReceiver(stale_timeout_ms=150.0, degraded_latency_ms=80.0, clock_ns_fn=lambda: now_ns)

    # Frame with 120 ms capture-to-rx latency -> DEGRADED
    pkt1 = FramePacket(
      cam_id=int(TeslaCameraId.REPEATER_LEFT),
      pixel_format=PixelFormat.GRAY8,
      frame_id=1,
      capture_ts_ns=now_ns - 120_000_000,
      send_ts_ns=now_ns - 10_000_000,
      width=32,
      height=32,
      payload=b"\x00" * 16,
    )
    rx.feed_bytes(encode_frame_packet(pkt1))
    assert rx.stats[int(TeslaCameraId.REPEATER_LEFT)].status == CameraHealthStatus.DEGRADED
    assert math.isclose(rx.stats[int(TeslaCameraId.REPEATER_LEFT)].p95_latency_ms, 120.0, abs_tol=1.0)

    # Skip frame_id 2 -> dropped_frames == 1
    pkt3 = FramePacket(
      cam_id=int(TeslaCameraId.REPEATER_LEFT),
      pixel_format=PixelFormat.GRAY8,
      frame_id=3,
      capture_ts_ns=now_ns - 20_000_000,
      send_ts_ns=now_ns - 5_000_000,
      width=32,
      height=32,
      payload=b"\x00" * 16,
    )
    rx.feed_bytes(encode_frame_packet(pkt3))
    assert rx.stats[int(TeslaCameraId.REPEATER_LEFT)].dropped_frames == 1

    # Advance clock by 200 ms -> STALE
    health = rx.refresh_health(now_ns=now_ns + 200_000_000)
    assert health[int(TeslaCameraId.REPEATER_LEFT)] == CameraHealthStatus.STALE


  # ---------------------------------------------------------------------------
  # 3. Extrinsic calibration & perception tests
  # ---------------------------------------------------------------------------

  def test_calibration_ground_pixel_roundtrip_and_online_refinement(self):
    bank = MultiCamCalibrationBank()
    # Test front_main, pillar_left, repeater_left, rear
    for cid, target_xy in [
      (TeslaCameraId.FRONT_MAIN, (20.0, 0.0)),
      (TeslaCameraId.PILLAR_LEFT, (3.0, 3.5)),
      (TeslaCameraId.REPEATER_LEFT, (-2.5, 2.2)),
      (TeslaCameraId.REAR, (-8.0, 0.5)),
    ]:
      cal = bank.get(cid)
      uv = cal.ground_to_pixel(target_xy[0], target_xy[1], 0.0)
      assert uv is not None, f"Point should be in front of {cid.name}"
      xy_back = cal.pixel_to_ground(uv[0], uv[1])
      assert xy_back is not None
      assert math.isclose(xy_back[0], target_xy[0], abs_tol=1e-3)
      assert math.isclose(xy_back[1], target_xy[1], abs_tol=1e-3)

    # Online refinement stays bounded and rejects huge outliers
    rep_l = bank.get(TeslaCameraId.REPEATER_LEFT)
    for _ in range(60):
      rep_l.update_online(v_ego_ms=28.0, yaw_rate_rad_s=0.0, observed_lane_y_m=-1.75, reference_lane_y_m=-1.85, confidence=0.9)
    assert rep_l.state.converged
    assert abs(rep_l.state.delta_pitch_rad) <= math.radians(3.0)

    prev_samples = rep_l.state.samples
    rep_l.update_online(v_ego_ms=28.0, yaw_rate_rad_s=0.0, observed_lane_y_m=-1.0, reference_lane_y_m=-2.5, confidence=0.9)
    assert rep_l.state.samples == prev_samples  # Outlier rejected


  def test_side_vehicle_tracker_and_cpu_lane_detector(self):
    assert "rtdetr_r18" in PRETRAINED_MODELS
    assert PRETRAINED_MODELS["rtdetr_r18"]["license"] == "Apache-2.0"

    bank = MultiCamCalibrationBank()
    cal = bank.get(TeslaCameraId.PILLAR_LEFT)
    tracker = SideVehicleTracker()

    # Vehicle in left lane moving closer laterally from y=3.6 m -> y=3.0 m over 0.5 s
    for i, y_iso in enumerate([3.6, 3.45, 3.3, 3.15, 3.0]):
      uv = cal.ground_to_pixel(2.0, y_iso, 0.0)
      assert uv is not None
      det = RawBBoxDetection(cam_id=int(TeslaCameraId.PILLAR_LEFT), x1=uv[0] - 20, y1=uv[1] - 40, x2=uv[0] + 20, y2=uv[1], score=0.9)
      tracks = tracker.update([det], bank, now_s=10.0 + i * 0.1)

    assert len(tracks) == 1
    tr = tracks[0]
    assert tr.side == "left"
    assert tr.lateral_gap_m < 1.5
    assert tr.lateral_closing_mps > 0.1

    # CPU repeater lane detector on synthetic frame
    cfg = MODEL_Y_JUNIPER_HW4_CAMERAS[TeslaCameraId.REPEATER_LEFT]
    src = SyntheticPatternSource(cfg)
    frame = src.read_frame()
    img = np.frombuffer(frame.data, dtype=np.uint8).reshape((frame.height, frame.width))
    y_op, conf = detect_repeater_lane_marking_cpu(img, TeslaCameraId.REPEATER_LEFT, bank)
    assert y_op is not None and conf > 0.2


  # ---------------------------------------------------------------------------
  # 4. Fusion & graceful fallback tests
  # ---------------------------------------------------------------------------

  def _nominal_lanes(self) -> LaneGeometry:
    return LaneGeometry(
      left_lane_y=-1.825,
      left_lane_prob=0.95,
      right_lane_y=1.825,
      right_lane_prob=0.95,
      left_road_edge_y=-5.0,
      left_road_edge_std=0.2,
      right_road_edge_y=5.0,
      right_road_edge_std=0.2,
    )


  def test_fusion_graceful_fallback_when_disabled_missing_or_stale(self):
    eng = MultiCamFusionEngine(max_age_ms=150.0)
    lanes = self._nominal_lanes()

    # Disabled -> exact CAN BSM passthrough
    out = eng.fuse(enabled=False, comma_lanes=lanes, can_left_bsm=True, can_right_bsm=False, perception=None, perception_age_ms=0.0)
    assert not out.multicam_active
    assert out.fallback_reason == "disabled"
    assert out.left_threat_scale == 1.0 and out.right_threat_scale == 0.0
    assert out.left_lane_change_blocked and not out.right_lane_change_blocked

    # Stale feed (> 150 ms) -> fallback to stock CAN BSM
    stale_pkt = PerceptionPacket(seq_id=1, capture_ts_ns=1)
    out_stale = eng.fuse(enabled=True, comma_lanes=lanes, can_left_bsm=False, can_right_bsm=True, perception=stale_pkt, perception_age_ms=220.0)
    assert not out_stale.multicam_active
    assert out_stale.fallback_reason == "stale_feed"
    assert out_stale.right_threat_scale == 1.0
    assert out_stale.right_lane_change_blocked


  def test_fusion_distance_scaled_lateral_buffer_and_controller_integration(self):
    eng = MultiCamFusionEngine()
    lanes = self._nominal_lanes()

    # 1) Far adjacent car (2.2 m gap, not closing) -> 0.0 threat (no overreaction!)
    far_pkt = PerceptionPacket(
      seq_id=1,
      capture_ts_ns=100,
      vehicles=(SideVehicleTrack(1, "left", 2.2, 0.0, 0.0, 0.0, 0.9, int(TeslaCameraId.PILLAR_LEFT)),),
    )
    out_far = eng.fuse(enabled=True, comma_lanes=lanes, can_left_bsm=True, can_right_bsm=False, perception=far_pkt, perception_age_ms=20.0)
    assert out_far.multicam_active
    assert math.isclose(out_far.left_threat_scale, 0.0, abs_tol=1e-6)

    # 2) Medium gap (1.5 m) -> ~0.5 threat -> ~0.125 m steady buffer shift
    med_pkt = PerceptionPacket(
      seq_id=2,
      capture_ts_ns=200,
      vehicles=(SideVehicleTrack(1, "left", 1.5, 0.0, 0.0, 0.0, 0.9, int(TeslaCameraId.PILLAR_LEFT)),),
    )
    out_med = eng.fuse(enabled=True, comma_lanes=lanes, can_left_bsm=True, can_right_bsm=False, perception=med_pkt, perception_age_ms=20.0)
    assert math.isclose(out_med.left_threat_scale, 0.5, abs_tol=0.05)

    buf = LateralBufferController()
    for _ in range(80):
      val = buf.update(
        enabled=True, lat_active=True, v_ego=28.0,
        left_blindspot=True, right_blindspot=False, lane_change_active=False,
        lanes=out_med.lanes, dt=0.05,
        left_threat_scale=out_med.left_threat_scale, right_threat_scale=out_med.right_threat_scale,
      )
    assert math.isclose(val, -0.125, abs_tol=0.015)

    # 3) Close encroaching car (0.8 m gap) -> full 1.0 threat -> -0.25 m shift
    close_pkt = PerceptionPacket(
      seq_id=3,
      capture_ts_ns=300,
      vehicles=(SideVehicleTrack(1, "left", 0.8, 0.0, 0.0, 0.3, 0.95, int(TeslaCameraId.PILLAR_LEFT)),),
    )
    out_close = eng.fuse(enabled=True, comma_lanes=lanes, can_left_bsm=True, can_right_bsm=False, perception=close_pkt, perception_age_ms=20.0)
    assert math.isclose(out_close.left_threat_scale, 1.0, abs_tol=1e-6)


  def test_fusion_lane_center_rescue_and_disagreement_rejection(self):
    eng = MultiCamFusionEngine(correction_smooth_alpha=1.0)
    # Comma mount is tilted so comma thinks lane center is +0.50 m right of true center
    tilted_comma = LaneGeometry(
      left_lane_y=-1.325, left_lane_prob=0.65,
      right_lane_y=2.325, right_lane_prob=0.65,
      left_road_edge_y=-5.0, left_road_edge_std=0.3,
      right_road_edge_y=5.0, right_road_edge_std=0.3,
    )
    # Both repeaters accurately see true wheel-level lane markings (-1.825, +1.825) -> width 3.65 m
    pkt = PerceptionPacket(
      seq_id=1,
      capture_ts_ns=100,
      lanes=build_side_lane_observation(-1.825, 0.92, 1.825, 0.92),
    )
    out = eng.fuse(enabled=True, comma_lanes=tilted_comma, can_left_bsm=False, can_right_bsm=False, perception=pkt, perception_age_ms=15.0)
    # comma_center_y = +0.50, side_center_y = 0.0 -> correction_m = +0.50 (shifts car LEFT back to center)
    assert math.isclose(out.lane_center_correction_m, 0.50, abs_tol=0.02)

    # Single-side corrupted outlier (> 0.45 m disagreement without other repeater) is rejected
    eng2 = MultiCamFusionEngine(correction_smooth_alpha=1.0)
    bad_pkt = PerceptionPacket(
      seq_id=2,
      capture_ts_ns=200,
      lanes=SideLaneObservation(left_lane_y_m=-0.2, left_lane_conf=0.9, right_lane_y_m=None, right_lane_conf=0.0),
    )
    out_bad = eng2.fuse(enabled=True, comma_lanes=self._nominal_lanes(), can_left_bsm=False, can_right_bsm=False, perception=bad_pkt, perception_age_ms=15.0)
    assert out_bad.lanes.left_lane_y is not None
    assert math.isclose(out_bad.lanes.left_lane_y, -1.825, abs_tol=1e-6)
    assert math.isclose(out_bad.lane_center_correction_m, 0.0, abs_tol=1e-6)


  def test_fusion_lane_change_rear_ttc_gating(self):
    eng = MultiCamFusionEngine()
    lanes = self._nominal_lanes()

    # Fast rear approacher in left lane: 25 m behind closing at 12 m/s -> TTC = 2.08 s (< 3.5 s) -> BLOCKED
    fast_rear = PerceptionPacket(
      seq_id=1,
      capture_ts_ns=100,
      vehicles=(SideVehicleTrack(9, "rear_left", 1.2, -25.0, 12.0, 0.0, 0.88, int(TeslaCameraId.REAR)),),
    )
    out_fast = eng.fuse(enabled=True, comma_lanes=lanes, can_left_bsm=False, can_right_bsm=False, perception=fast_rear, perception_age_ms=20.0)
    assert out_fast.left_lane_change_blocked is True
    assert out_fast.right_lane_change_blocked is False

    # Distant slow rear car: 35 m behind closing at 4 m/s -> TTC = 8.75 s (> 3.5 s) -> CLEAR
    slow_rear = PerceptionPacket(
      seq_id=2,
      capture_ts_ns=200,
      vehicles=(SideVehicleTrack(10, "rear_left", 1.2, -35.0, 4.0, 0.0, 0.88, int(TeslaCameraId.REAR)),),
    )
    out_slow = eng.fuse(enabled=True, comma_lanes=lanes, can_left_bsm=False, can_right_bsm=False, perception=slow_rear, perception_age_ms=20.0)
    assert out_slow.left_lane_change_blocked is False

def test_fusion_unmarked_repeaters_do_not_zero_lane_confidence():
  eng = MultiCamFusionEngine(correction_smooth_alpha=1.0)
  unmarked = LaneGeometry(
    left_lane_y=None, left_lane_prob=0.05,
    right_lane_y=None, right_lane_prob=0.04,
    left_road_edge_y=-3.6, left_road_edge_std=0.25,
    right_road_edge_y=3.6, right_road_edge_std=0.25,
  )
  pkt = PerceptionPacket(
    seq_id=1,
    capture_ts_ns=100,
    lanes=SideLaneObservation(left_lane_y_m=None, left_lane_conf=0.0, right_lane_y_m=None, right_lane_conf=0.0),
    vehicles=(SideVehicleTrack(1, "left", 1.1, 0.0, 0.0, 0.0, 0.9, int(TeslaCameraId.PILLAR_LEFT)),),
  )
  out = eng.fuse(enabled=True, comma_lanes=unmarked, can_left_bsm=True, can_right_bsm=False, perception=pkt, perception_age_ms=15.0)
  assert out.lane_center_correction_m == pytest.approx(0.0)
  assert out.lane_confidence >= 0.40
  assert out.left_threat_scale > 0.0
