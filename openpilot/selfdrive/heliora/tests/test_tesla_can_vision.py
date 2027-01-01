"""Unit tests for Tesla CAN vision parsing, fusion, UAE speed limits, and safety clamps."""
from __future__ import annotations

import math
import unittest

from opendbc.can.packer import CANPacker
from openpilot.cereal import messaging
from openpilot.selfdrive.heliora.tesla_can_vision import (
  THREAT_COLLISION,
  THREAT_GENTLE,
  THREAT_STRONG,
  TeslaCanVisionParser,
  clamp_away_from_collision,
  fuse_can_vision,
  vision_from_signals,
)
from openpilot.selfdrive.heliora.uae import resolve_uae_speed_limit_kph, tesla_limit_to_kph
from openpilot.selfdrive.modeld.lateral_offset import (
  MAX_BUFFER_OFFSET,
  LaneGeometry,
  LateralBufferController,
)
from openpilot.system.heliora_multicam.fusion import MultiCamFusionEngine


STANDARD_LANES = LaneGeometry(
  left_lane_y=-1.80,
  left_lane_prob=0.95,
  right_lane_y=1.80,
  right_lane_prob=0.95,
  left_road_edge_y=-3.60,
  left_road_edge_std=0.2,
  right_road_edge_y=3.60,
  right_road_edge_std=0.2,
)
DT = 0.05


class TestTeslaCanVisionParse(unittest.TestCase):
  def test_missing_signals_are_invalid_and_inert(self):
    vis = vision_from_signals(None)
    assert not vis.valid
    assert vis.left_threat_scale == 0.0
    assert not vis.left_lane_change_blocked

  def test_level1_bsm_is_gentle_and_blocks_lane_change(self):
    vis = vision_from_signals({
      "DAS_blindSpotRearLeft": 1,
      "DAS_blindSpotRearRight": 0,
      "DAS_sideCollisionWarning": 0,
      "DAS_sideCollisionAvoid": 0,
      "DAS_autoLaneChangeState": 8,
      "DAS_laneDepartureWarning": 0,
    })
    assert vis.valid
    assert math.isclose(vis.left_threat_scale, THREAT_GENTLE)
    assert vis.right_threat_scale == 0.0
    assert vis.left_lane_change_blocked
    assert not vis.right_lane_change_blocked

  def test_level2_and_sca_are_strong(self):
    vis = vision_from_signals({
      "DAS_blindSpotRearLeft": 2,
      "DAS_blindSpotRearRight": 0,
      "DAS_sideCollisionWarning": 0,
      "DAS_sideCollisionAvoid": 1,  # AVOID_LEFT
      "DAS_autoLaneChangeState": 0,
    })
    assert math.isclose(vis.left_threat_scale, THREAT_COLLISION)
    assert vis.left_side_collision
    assert vis.keep_away_during_lane_change

  def test_sca_idle_value_two_does_not_invent_right_threat(self):
    vis = vision_from_signals({
      "DAS_blindSpotRearLeft": 0,
      "DAS_blindSpotRearRight": 0,
      "DAS_sideCollisionWarning": 0,
      "DAS_sideCollisionAvoid": 2,  # resting value on public Model 3/Y logs
    })
    assert vis.right_threat_scale == 0.0
    assert not vis.right_side_collision
    assert not vis.right_lane_change_blocked
    assert not vis.keep_away_during_lane_change

  def test_scw_right_and_alc_ttc_block_right(self):
    vis = vision_from_signals({
      "DAS_blindSpotRearLeft": 0,
      "DAS_blindSpotRearRight": 0,
      "DAS_sideCollisionWarning": 2,  # WARN_RIGHT
      "DAS_sideCollisionAvoid": 0,
      "DAS_autoLaneChangeState": 24,  # ALC_BLOCKED_VEH_TTC_R
    })
    assert vis.right_side_collision
    assert vis.right_lane_change_blocked
    assert math.isclose(vis.right_threat_scale, THREAT_COLLISION)

  def test_alc_abort_side_obstacle_left(self):
    vis = vision_from_signals({
      "DAS_blindSpotRearLeft": 0,
      "DAS_blindSpotRearRight": 0,
      "DAS_autoLaneChangeState": 15,  # ALC_ABORT_SIDE_OBSTACLE_PRESENT_L
    })
    assert vis.left_lane_change_blocked
    assert not vis.right_lane_change_blocked

  def test_can_parser_roundtrip_das_status(self):
    packer = CANPacker("tesla_model3_party")
    parser = TeslaCanVisionParser()
    msg = packer.make_can_msg("DAS_status", 2, {
      "DAS_blindSpotRearLeft": 1,
      "DAS_blindSpotRearRight": 2,
      "DAS_sideCollisionWarning": 3,
      "DAS_sideCollisionAvoid": 1,
      "DAS_fusedSpeedLimit": 100,
      "DAS_visionOnlySpeedLimit": 120,
      "DAS_autoLaneChangeState": 11,
      "DAS_laneDepartureWarning": 1,
      "DAS_statusCounter": 1,
    })
    vis = parser.update([(1_000_000, [msg])])
    assert vis.valid
    assert vis.left_blindspot_level == 1
    assert vis.right_blindspot_level == 2
    assert vis.side_collision_warning == 3
    assert vis.side_collision_avoid == 1
    assert vis.left_lane_change_blocked and vis.right_lane_change_blocked
    assert vis.resolved_speed_limit_kph is not None
    assert math.isclose(vis.resolved_speed_limit_kph, 100.0)


class TestCanVisionFusion(unittest.TestCase):
  def test_can_only_replaces_binary_fallback_with_levels(self):
    eng = MultiCamFusionEngine()
    fused = eng.fuse(
      enabled=False, comma_lanes=STANDARD_LANES,
      can_left_bsm=True, can_right_bsm=False,
      perception=None, perception_age_ms=float("inf"),
    )
    assert not fused.multicam_active
    das = vision_from_signals({
      "DAS_blindSpotRearLeft": 1,
      "DAS_blindSpotRearRight": 0,
    })
    out = fuse_can_vision(fused, das)
    assert out.can_vision_active
    assert math.isclose(out.left_threat_scale, THREAT_GENTLE)
    assert out.left_lane_change_blocked

  def test_camera_and_can_take_max_threat(self):
    eng = MultiCamFusionEngine()
    fused = eng.fuse(
      enabled=False, comma_lanes=STANDARD_LANES,
      can_left_bsm=False, can_right_bsm=False,
      perception=None, perception_age_ms=float("inf"),
    )
    # Pretend camera fusion already produced a modest right threat
    from dataclasses import replace
    fused = replace(fused, multicam_active=True, right_threat_scale=0.4, fallback_reason="")
    das = vision_from_signals({
      "DAS_blindSpotRearRight": 2,
      "DAS_sideCollisionAvoid": 2,
    })
    out = fuse_can_vision(fused, das)
    assert math.isclose(out.right_threat_scale, THREAT_STRONG)
    assert out.multicam_active and out.can_vision_active

  def test_invalid_das_leaves_fusion_unchanged(self):
    eng = MultiCamFusionEngine()
    fused = eng.fuse(
      enabled=False, comma_lanes=STANDARD_LANES,
      can_left_bsm=True, can_right_bsm=False,
      perception=None, perception_age_ms=float("inf"),
    )
    out = fuse_can_vision(fused, vision_from_signals(None))
    assert out.left_threat_scale == fused.left_threat_scale
    assert not out.can_vision_active


class TestLateralBufferCanVision(unittest.TestCase):
  def test_level1_shift_is_gentle_and_within_max(self):
    ctrl = LateralBufferController()
    for _ in range(120):
      ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
        left_threat_scale=THREAT_GENTLE, right_threat_scale=0.0,
      )
    assert ctrl.current_offset < 0.0
    assert abs(ctrl.current_offset) <= MAX_BUFFER_OFFSET + 1e-9
    assert math.isclose(ctrl.current_offset, -MAX_BUFFER_OFFSET * THREAT_GENTLE, abs_tol=1e-6)

  def test_level2_shift_is_stronger_but_still_capped(self):
    gentle = LateralBufferController()
    strong = LateralBufferController()
    for _ in range(120):
      gentle.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
        left_threat_scale=THREAT_GENTLE, right_threat_scale=0.0,
      )
      strong.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
        left_threat_scale=THREAT_STRONG, right_threat_scale=0.0,
      )
    assert abs(strong.current_offset) > abs(gentle.current_offset)
    assert math.isclose(strong.current_offset, -MAX_BUFFER_OFFSET * THREAT_STRONG, abs_tol=1e-6)

  def test_scw_keeps_away_during_lane_change_and_never_toward(self):
    ctrl = LateralBufferController()
    for _ in range(120):
      off = ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=True, lanes=STANDARD_LANES, dt=DT,
        left_threat_scale=THREAT_GENTLE, right_threat_scale=0.0,
        keep_away_during_lane_change=True,
        left_side_collision=True, right_side_collision=False,
      )
    assert off < 0.0  # shift RIGHT, away from left SCW
    das = vision_from_signals({"DAS_sideCollisionWarning": 1})
    assert clamp_away_from_collision(+0.10, das) == 0.0
    assert clamp_away_from_collision(-0.10, das) < 0.0

  def test_can_frames_reach_the_shift(self):
    """From the bytes on the CAN socket to meters, at the 2 Hz Tesla sends them. The 3.6 m lane has room for 0.45 m."""
    packer = CANPacker("tesla_model3_party")
    for status, expected in (({"DAS_blindSpotRearLeft": 1}, -0.30), ({"DAS_blindSpotRearRight": 2}, 0.40),
                             ({"DAS_blindSpotRearLeft": 1, "DAS_sideCollisionWarning": 1}, -0.45), ({}, 0.0)):
      parser, ctrl = TeslaCanVisionParser(), LateralBufferController()
      for i in range(120):
        frames = [packer.make_can_msg("DAS_status", 2, status)] if i % 10 == 0 else [(0x7FF, b"\x00" * 8, 2)]
        msg = messaging.new_message("can", len(frames))
        msg.logMonoTime = int(i * DT * 1e9) + 1
        msg.can = [{"address": a, "dat": d, "src": b} for a, d, b in frames]
        das = parser.update_from_capnp_bytes([msg.to_bytes()])
        assert das.valid
        off = ctrl.update(enabled=True, lat_active=True, v_ego=25.0, left_blindspot=False, right_blindspot=False,
                          lane_change_active=False, lanes=STANDARD_LANES, dt=DT, left_threat_scale=das.left_threat_scale,
                          right_threat_scale=das.right_threat_scale, left_side_collision=das.left_side_collision)
      assert math.isclose(off, expected, abs_tol=1e-3)

  def test_warnings_expire_when_tesla_stops_sending_them(self):
    packer = CANPacker("tesla_model3_party")
    parser = TeslaCanVisionParser()
    assert parser.update([(1, [packer.make_can_msg("DAS_status", 2, {"DAS_sideCollisionWarning": 1})])]).left_side_collision
    other = [(0x7FF, b"\x00" * 8, 2)]
    assert parser.update([(int(1e9), other)]).left_side_collision
    assert not parser.update([(int(3e9), other)]).valid

  def test_a_frozen_message_expires_too(self):
    packer, parser = CANPacker("tesla_model3_party"), TeslaCanVisionParser()
    for i in range(6):  # the counter runs, then the same message comes again and again
      vis = parser.update([(int((1.0 + 0.5 * i) * 1e9), [packer.make_can_msg("DAS_status", 2, {"DAS_statusCounter": i})])])
    assert vis.valid
    frozen = [packer.make_can_msg("DAS_status", 2, {"DAS_statusCounter": 5})]
    assert parser.update([(int(4.0e9), frozen)]).valid
    assert not parser.update([(int(5.5e9), frozen)]).valid
    assert parser.update([(int(6.0e9), [packer.make_can_msg("DAS_status", 2, {"DAS_statusCounter": 6})])]).valid

  def test_a_silent_bus_expires(self):
    packer, parser = CANPacker("tesla_model3_party"), TeslaCanVisionParser()
    assert parser.update([(1, [packer.make_can_msg("DAS_status", 2, {"DAS_statusCounter": 1})])]).valid
    assert parser.update_from_capnp_bytes([]).valid
    parser.last_heard -= 2.0
    assert not parser.update_from_capnp_bytes([]).valid

  def test_default_without_das_matches_binary_bsm(self):
    ctrl = LateralBufferController()
    for _ in range(120):
      ctrl.update(
        enabled=True, lat_active=True, v_ego=25.0,
        left_blindspot=True, right_blindspot=False,
        lane_change_active=False, lanes=STANDARD_LANES, dt=DT,
      )
    assert math.isclose(ctrl.current_offset, -MAX_BUFFER_OFFSET * THREAT_GENTLE, abs_tol=1e-6)


class TestUaeSpeedLimits(unittest.TestCase):
  def test_sna_and_none_are_ignored(self):
    assert tesla_limit_to_kph(0.0, 0) is None
    assert tesla_limit_to_kph(155.0, 0) is None
    assert resolve_uae_speed_limit_kph(0.0, 0.0, 0.0, 0) is None

  def test_metric_fused_limit(self):
    kph = tesla_limit_to_kph(120.0, 0)
    assert kph is not None
    assert math.isclose(kph, 120.0)

  def test_imperial_converts_to_kph(self):
    kph = tesla_limit_to_kph(60.0, 1)  # 60 mph
    assert kph is not None
    assert math.isclose(kph, 60.0 * 1.609344, rel_tol=1e-6)

  def test_conservative_min_of_sources(self):
    lim = resolve_uae_speed_limit_kph(120.0, 100.0, 0.0, 0)
    assert lim is not None
    assert math.isclose(lim, 100.0)


class TestDesireHelperAbort(unittest.TestCase):
  def test_abort_lane_change_when_side_becomes_blocked(self):
    from types import SimpleNamespace
    from openpilot.cereal import log
    from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper

    dh = DesireHelper()
    cs = SimpleNamespace(
      vEgo=30.0, leftBlinker=False, rightBlinker=False,
      steeringPressed=False, steeringTorque=0.0,
      brakePressed=False, leftBlindspot=False, rightBlindspot=False,
    )
    dh.update(cs, True, 0.0)
    cs.leftBlinker = True
    dh.update(cs, True, 0.0)
    assert dh.lane_change_state == log.LaneChangeState.preLaneChange
    cs.steeringPressed = True
    cs.steeringTorque = 2.0
    dh.update(cs, True, 1.0)
    assert dh.lane_change_state == log.LaneChangeState.laneChangeStarting
    dh.update(cs, True, 1.0, left_multicam_blocked=True)
    assert dh.lane_change_state == log.LaneChangeState.preLaneChange
    assert dh.desire == log.Desire.none


if __name__ == "__main__":
  unittest.main()
