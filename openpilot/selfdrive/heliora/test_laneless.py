"""Unit tests for laneless / faded-line corridor fusion."""
from __future__ import annotations

from pathlib import Path

import pytest

from openpilot.selfdrive.heliora.laneless import (
  AdjacentVehicle,
  CanLanelessCues,
  DAS_ROAD_ADDR,
  decode_das_laneless_cues,
  fuse_corridor,
  ldw_from_corridor,
)
from openpilot.selfdrive.modeld.lateral_offset import LaneGeometry, LateralBufferController

REPO = Path(__file__).resolve().parents[3]


def test_steering_source_is_model_path_not_lane_lines():
  src = (REPO / "openpilot/selfdrive/modeld/modeld.py").read_text()
  assert "get_curvature_from_plan" in src
  assert "desiredCurvature" in src
  # Lateral action is taken from the plan / action head, not from laneLines.
  action_fn = src.split("def get_action_from_model", 1)[1].split("class ChestnutGpuState", 1)[0]
  assert "laneLine" not in action_fn
  assert "lane_lines" not in action_fn


def test_calibrationd_does_not_subscribe_to_lane_lines():
  src = (REPO / "openpilot/selfdrive/locationd/calibrationd.py").read_text()
  assert "cameraOdometry" in src
  assert "laneLine" not in src
  assert "lane_line" not in src
  controlsd = (REPO / "openpilot/selfdrive/controls/controlsd.py").read_text()
  assert "model_v2.action.desiredCurvature" in controlsd


def test_fuse_corridor_laneless_uses_path_and_edges():
  c = fuse_corridor(
    left_lane_prob=0.05,
    right_lane_prob=0.04,
    left_road_edge_y=-3.6,
    left_road_edge_std=0.2,
    right_road_edge_y=3.6,
    right_road_edge_std=0.2,
    path_y=0.0,
  )
  assert c.laneless
  assert c.lateral_control_ok
  assert c.left_y < -1.0
  assert c.right_y > 1.0
  assert c.left_source in ("road_edge", "model_path", "lane_line")
  assert c.right_source in ("road_edge", "model_path", "lane_line")


def test_fuse_corridor_never_disables_lateral():
  c = fuse_corridor()
  assert c.lateral_control_ok is True
  assert c.laneless is True


def test_adjacent_vehicle_implies_lane_to_right():
  c = fuse_corridor(
    left_lane_prob=0.1,
    right_lane_prob=0.1,
    adjacent_right=AdjacentVehicle(y_m=3.4, confidence=0.9),
  )
  assert c.lane_to_right


def test_das_road_decode_and_ldw():
  cues = decode_das_laneless_cues(
    das_status={"DAS_laneDepartureWarning": 1, "DAS_blindSpotRearLeft": 1, "DAS_blindSpotRearRight": 0,
                "DAS_sideCollisionWarning": 0},
    das_status2={"DAS_ppOffsetDesiredRamp": 0.12},
    das_road={"DAS_stopLineDist": 18.5, "DAS_trafficLightColor": 2},
  )
  assert cues.valid
  assert cues.lane_departure_warning == 1
  assert cues.left_blindspot
  assert cues.pp_offset_m == pytest.approx(0.12)
  assert cues.stop_line_dist_m == pytest.approx(18.5)
  assert DAS_ROAD_ADDR == 605  # 0x25D

  corridor = fuse_corridor(left_lane_prob=0.1, right_lane_prob=0.1, path_y=0.0)
  left, right = ldw_from_corridor(
    corridor=corridor,
    left_lane_change_prob=0.0,
    right_lane_change_prob=0.0,
    can=cues,
  )
  assert left and not right


def test_buffer_uses_adjacent_vehicle_when_lines_missing():
  ctrl = LateralBufferController()
  lanes = LaneGeometry(
    left_lane_prob=0.05,
    right_lane_prob=0.05,
    adjacent_left=AdjacentVehicle(y_m=-3.3, confidence=0.9),
    can_cues=CanLanelessCues(left_blindspot=True, valid=True),
  )
  off = 0.0
  for _ in range(80):
    off = ctrl.update(
      enabled=True, lat_active=True, v_ego=25.0,
      left_blindspot=True, right_blindspot=False,
      lane_change_active=False, lanes=lanes, dt=0.05,
    )
  assert off < 0.0
