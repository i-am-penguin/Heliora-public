"""Unit tests for the night path stabiliser."""
import numpy as np

from openpilot.selfdrive.heliora.night_path import NightPathStabilizer, is_night_frame


def test_day_frame_passthrough():
  stab = NightPathStabilizer()
  y = np.linspace(0.0, 0.4, 10)
  out = stab.stabilize_plan(np.linspace(0, 40, 10), y, night=False)
  np.testing.assert_allclose(out, y)


def test_night_blend_moves_toward_road_centre():
  stab = NightPathStabilizer(ema_alpha=1.0, edge_blend=0.5, lead_blend=0.0)
  y = np.full(10, 0.80)
  left = np.full(10, -1.8)
  right = np.full(10, 1.8)
  out = stab.stabilize_plan(np.linspace(0, 40, 10), y, night=True, road_left_y=left, road_right_y=right)
  assert abs(float(out[5])) < abs(float(y[5]))


def test_night_detects_dark_frame():
  dark = np.full((16, 16, 3), 20, dtype=np.uint8)
  bright = np.full((16, 16, 3), 140, dtype=np.uint8)
  assert is_night_frame(dark)
  assert not is_night_frame(bright)
