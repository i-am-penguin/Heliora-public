"""Unit tests for Tesla UI/DAS navigation CAN decoding."""
from __future__ import annotations

import unittest

from openpilot.selfdrive.heliora.tesla_nav import (
  DAS_BODY_ADDR,
  UI_MAP_ADDR,
  decode_ui_driver_assist_map,
  tesla_nav_desire,
  update_from_can,
)


def _pack_map(*, nav=1, dist_raw=8, left=0, right=1, road=4, limit=21, units_kph=1, controlled=1, streets=1) -> bytes:
  data = bytearray(8)
  # Intel bit packing matching model3dbc UI_driverAssistMapData
  data[0] = (road & 0x7) << 3 | (units_kph & 1) << 7
  data[1] = (limit & 0x1F)
  data[3] = (streets & 0x3) << 2 | (nav & 1) << 5
  data[4] = (dist_raw & 0x1F) | (controlled & 1) << 5 | (left & 1) << 6 | (right & 1) << 7
  return bytes(data)


class TestTeslaNavDecode(unittest.TestCase):
  def test_map_fields(self):
    st = decode_ui_driver_assist_map(_pack_map())
    self.assertTrue(st.seen_map)
    self.assertTrue(st.nav_route_active)
    self.assertEqual(st.next_branch_m, 80.0)
    self.assertTrue(st.next_right_offramp)
    self.assertFalse(st.next_left_offramp)
    self.assertEqual(st.road_class, 4)
    self.assertTrue(st.controlled_access)
    self.assertEqual(st.map_speed_limit_kph, 100.0)

  def test_sna_distance(self):
    st = decode_ui_driver_assist_map(_pack_map(dist_raw=31))
    self.assertEqual(st.next_branch_m, float("inf"))

  def test_right_exit_desire(self):
    st = decode_ui_driver_assist_map(_pack_map(right=1, left=0))
    desire, dist, mtype = tesla_nav_desire(st)
    self.assertEqual(desire, "turnRight")
    self.assertEqual(mtype, "off ramp")
    self.assertEqual(dist, 80.0)

  def test_fork_without_a_side_is_not_guessed(self):
    # No side flag, or both: the frame does not say which branch the route takes.
    for streets in (2, 3):
      for side in (0, 1):
        with self.subTest(streets=streets, side=side):
          st = decode_ui_driver_assist_map(_pack_map(streets=streets, left=side, right=side))
          self.assertEqual(tesla_nav_desire(st), ("none", 80.0, "fork"))

  def test_fork_with_a_side_follows_it(self):
    for left, right, want in ((1, 0, "turnLeft"), (0, 1, "turnRight")):
      with self.subTest(want=want):
        st = decode_ui_driver_assist_map(_pack_map(streets=2, left=left, right=right))
        self.assertEqual(tesla_nav_desire(st)[0], want)

  def test_missing_frame_unusable(self):
    st = update_from_can([])
    self.assertFalse(st.usable)
    self.assertEqual(tesla_nav_desire(st)[0], "none")

  def test_update_from_can_any_bus(self):
    frame = _pack_map()
    st = update_from_can([(UI_MAP_ADDR, frame, 2)])
    self.assertTrue(st.usable)
    self.assertEqual(st.source_bus, 2)

  def test_body_controls_read_only(self):
    body = bytes([0x00, 0x01, 0x02, 0, 0, 0, 0, 0])  # turn request bits in byte 1
    st = update_from_can([(DAS_BODY_ADDR, body, 2)])
    self.assertGreaterEqual(st.das_turn_request, 0)


if __name__ == "__main__":
  unittest.main()
