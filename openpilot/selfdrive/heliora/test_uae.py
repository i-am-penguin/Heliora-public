"""Unit tests for Heliora UAE localization pure logic."""
import unittest

from opendbc.car import Bus

from openpilot.selfdrive.heliora.uae import (
  AdvisoryDebounce,
  SpeedLimitTracker,
  apply_speed_limit_cap,
  clamp_offset_kph,
  curve_params,
  decode_tesla_speed_limit,
  keep_right_advisory,
  lane_exists_to_right,
  over_speed_limit,
  select_tesla_speed_limit,
  speed_limit_cap_kph,
  CURVE_LOOKAHEAD_STOCK,
  CURVE_LOOKAHEAD_UAE,
  CURVE_MAX_LAT_ACCEL_STOCK,
  CURVE_MAX_LAT_ACCEL_UAE,
)


class TestDecode(unittest.TestCase):
  def test_kph(self):
    for raw, expected in [(0, 0.0), (155, 0.0), (5, 5.0), (30, 30.0), (60, 60.0),
                          (100, 100.0), (120, 120.0), (140, 140.0), (150, 150.0)]:
      with self.subTest(raw=raw):
        self.assertEqual(decode_tesla_speed_limit(raw, True), expected)

  def test_unknown_units_assume_kph(self):
    self.assertEqual(decode_tesla_speed_limit(120, None), 120.0)

  def test_mph_units_convert(self):
    self.assertAlmostEqual(decode_tesla_speed_limit(60, False), 96.56064)

  def test_invalid(self):
    self.assertEqual(decode_tesla_speed_limit(None, True), 0.0)
    self.assertEqual(decode_tesla_speed_limit(float('nan'), True), 0.0)
    self.assertEqual(decode_tesla_speed_limit(200, True), 0.0)

  def test_select_prefers_fused(self):
    self.assertEqual(select_tesla_speed_limit(100, 80, True), 100.0)
    self.assertEqual(select_tesla_speed_limit(0, 80, True), 80.0)
    self.assertEqual(select_tesla_speed_limit(155, 80, True), 80.0)
    self.assertEqual(select_tesla_speed_limit(0, 155, True), 0.0)
    self.assertEqual(select_tesla_speed_limit(0, 0, True), 0.0)


class TestTracker(unittest.TestCase):
  def test_hold_then_drop(self):
    tr = SpeedLimitTracker(hold_s=3.0)
    self.assertEqual(tr.update(120, 0.0), 120)
    self.assertEqual(tr.update(0, 1.0), 120)
    self.assertEqual(tr.update(0, 2.9), 120)
    self.assertEqual(tr.update(0, 3.5), 0)

  def test_change(self):
    tr = SpeedLimitTracker()
    tr.update(120, 0.0)
    self.assertEqual(tr.update(100, 0.5), 100)
    self.assertEqual(tr.update(0, 1.0), 100)
    self.assertEqual(tr.update(80, 1.5), 80)


class TestCap(unittest.TestCase):
  def test_disabled_passthrough(self):
    self.assertEqual(apply_speed_limit_cap(140, 120, 0, enabled=False), 140)

  def test_default_offset_never_exceeds_limit(self):
    self.assertEqual(apply_speed_limit_cap(140, 120, 0, enabled=True), 120)
    self.assertEqual(apply_speed_limit_cap(110, 120, 0, enabled=True), 110)

  def test_unknown_limit_no_cap(self):
    self.assertEqual(apply_speed_limit_cap(140, 0, 0, enabled=True), 140)

  def test_offsets(self):
    self.assertEqual(apply_speed_limit_cap(140, 120, -10, enabled=True), 110)
    self.assertEqual(apply_speed_limit_cap(140, 120, 5, enabled=True), 125)

  def test_offset_clamped(self):
    self.assertEqual(clamp_offset_kph(50), 20)
    self.assertEqual(clamp_offset_kph(-50), -20)
    self.assertEqual(clamp_offset_kph("bad"), 0)
    self.assertEqual(clamp_offset_kph(None), 0)
    self.assertEqual(apply_speed_limit_cap(140, 100, -20, enabled=True), 80)

  def test_min_cap_floor(self):
    self.assertEqual(speed_limit_cap_kph(30, -20), 20.0)
    self.assertEqual(speed_limit_cap_kph(0, 0), 0.0)

  def test_over_limit_display(self):
    self.assertFalse(over_speed_limit(120 / 3.6, 120))
    self.assertTrue(over_speed_limit(125 / 3.6, 120))
    self.assertFalse(over_speed_limit(150 / 3.6, 0))


class TestLaneAndAdvisory(unittest.TestCase):
  # lane lines: [outer left, left, right, outer right]; +y left
  def test_lane_to_right_outer_line(self):
    self.assertTrue(lane_exists_to_right([0.1, 0.9, 0.9, 0.8], [5.4, 1.8, -1.8, -5.4]))

  def test_no_lane_to_right(self):
    self.assertFalse(lane_exists_to_right([0.1, 0.9, 0.9, 0.1], [5.4, 1.8, -1.8, -5.0], road_edge_y0=-2.6))

  def test_right_line_not_visible(self):
    self.assertFalse(lane_exists_to_right([0.1, 0.9, 0.2, 0.8], [5.4, 1.8, -1.8, -5.4]))

  def test_short_inputs(self):
    self.assertFalse(lane_exists_to_right([], []))
    self.assertFalse(lane_exists_to_right([0.9, 0.9], [1.0]))

  def test_advisory_slow_on_highway_with_right_lane(self):
    self.assertTrue(keep_right_advisory(120, 90 / 3.6, True))

  def test_advisory_not_when_near_limit(self):
    self.assertFalse(keep_right_advisory(120, 110 / 3.6, True))

  def test_advisory_not_in_right_lane(self):
    self.assertFalse(keep_right_advisory(120, 90 / 3.6, False))

  def test_advisory_not_on_urban_road(self):
    self.assertFalse(keep_right_advisory(80, 50 / 3.6, True))

  def test_advisory_not_low_speed(self):
    self.assertFalse(keep_right_advisory(120, 30 / 3.6, True))

  def test_advisory_suppressed_by_blinker(self):
    self.assertFalse(keep_right_advisory(120, 90 / 3.6, True, left_blinker=True))
    self.assertFalse(keep_right_advisory(120, 90 / 3.6, True, right_blinker=True))

  def test_debounce(self):
    d = AdvisoryDebounce(hold_s=4.0)
    self.assertFalse(d.update(True, 0.0))
    self.assertFalse(d.update(True, 3.9))
    self.assertTrue(d.update(True, 4.0))
    self.assertFalse(d.update(False, 4.1))
    self.assertFalse(d.update(True, 4.2))


class TestCurve(unittest.TestCase):
  def test_stock(self):
    self.assertEqual(curve_params(False), (CURVE_MAX_LAT_ACCEL_STOCK, CURVE_LOOKAHEAD_STOCK))

  def test_conservative_is_more_cautious(self):
    lat, look = curve_params(True)
    self.assertEqual(lat, CURVE_MAX_LAT_ACCEL_UAE)
    self.assertLess(lat, CURVE_MAX_LAT_ACCEL_STOCK)
    self.assertEqual(look, CURVE_LOOKAHEAD_UAE)
    self.assertGreater(look, CURVE_LOOKAHEAD_STOCK)


class TestTeslaCarStateCan(unittest.TestCase):
  """Feed synthetic DAS_status (0x39B, autopilot party bus 2) + DI_state frames through Tesla CarState."""

  @staticmethod
  def _fix_das(m, i):
    addr, dat, bus = m
    d = bytearray(dat)
    d[6] = (d[6] & 0xF0) | (i & 0x0F)
    d[7] = ((addr & 0xFF) + (addr >> 8) + sum(d[:7])) & 0xFF
    return (addr, bytes(d), bus)

  def _run(self, fused, vision, units_kph):
    from opendbc.can.packer import CANPacker
    from opendbc.car import structs
    from opendbc.car.tesla.carstate import CarState
    from opendbc.car.tesla.values import CAR
    pk = CANPacker('tesla_model3_party')
    CP = structs.CarParams(carFingerprint=CAR.TESLA_MODEL_Y)
    cs = CarState(CP)
    parsers = cs.get_can_parsers(CP)
    for i in range(8):
      msgs = [self._fix_das(pk.make_can_msg("DAS_status", 2, {"DAS_fusedSpeedLimit": fused, "DAS_visionOnlySpeedLimit": vision}), i),
              pk.make_can_msg("DI_state", 0, {"DI_speedUnits": int(units_kph)})]
      for p in parsers.values():
        p.update([(i * 10_000_000, msgs)])
      # reading registers lazily-added messages in this synthetic setup
      _ = parsers[Bus.party].vl["DI_state"]["DI_speedUnits"]
      _ = parsers[Bus.ap_party].vl["DAS_status"]["DAS_fusedSpeedLimit"]
    cs.update(parsers)
    return cs.speed_limit_kph

  def test_decode(self):
    cases = [
      (120, 0, True, 120.0),
      (0, 80, True, 80.0),
      (100, 110, True, 100.0),
      (0, 0, True, 0.0),
      (155, 155, True, 0.0),
      (155, 40, True, 40.0),
      (60, 60, False, 60 * 1.609344),
    ]
    for fused, vision, units_kph, expected in cases:
      with self.subTest(fused=fused, vision=vision, units_kph=units_kph):
        self.assertAlmostEqual(self._run(fused, vision, units_kph), expected)
