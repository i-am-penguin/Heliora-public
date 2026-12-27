"""Unit tests for Heliora UAE localisation pure logic."""
import pytest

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


class TestDecode:
  @pytest.mark.parametrize("raw,expected", [(0, 0.0), (155, 0.0), (5, 5.0), (30, 30.0), (60, 60.0),
                                            (100, 100.0), (120, 120.0), (140, 140.0), (150, 150.0)])
  def test_kph(self, raw, expected):
    assert decode_tesla_speed_limit(raw, True) == expected

  def test_unknown_units_assume_kph(self):
    assert decode_tesla_speed_limit(120, None) == 120.0

  def test_mph_units_convert(self):
    assert decode_tesla_speed_limit(60, False) == pytest.approx(96.56064)

  def test_invalid(self):
    assert decode_tesla_speed_limit(None, True) == 0.0
    assert decode_tesla_speed_limit(float('nan'), True) == 0.0
    assert decode_tesla_speed_limit(200, True) == 0.0

  def test_select_prefers_fused(self):
    assert select_tesla_speed_limit(100, 80, True) == 100.0
    assert select_tesla_speed_limit(0, 80, True) == 80.0
    assert select_tesla_speed_limit(155, 80, True) == 80.0
    assert select_tesla_speed_limit(0, 155, True) == 0.0
    assert select_tesla_speed_limit(0, 0, True) == 0.0


class TestTracker:
  def test_hold_then_drop(self):
    tr = SpeedLimitTracker(hold_s=3.0)
    assert tr.update(120, 0.0) == 120
    assert tr.update(0, 1.0) == 120
    assert tr.update(0, 2.9) == 120
    assert tr.update(0, 3.5) == 0

  def test_change(self):
    tr = SpeedLimitTracker()
    tr.update(120, 0.0)
    assert tr.update(100, 0.5) == 100
    assert tr.update(0, 1.0) == 100
    assert tr.update(80, 1.5) == 80


class TestCap:
  def test_disabled_passthrough(self):
    assert apply_speed_limit_cap(140, 120, 0, enabled=False) == 140

  def test_default_offset_never_exceeds_limit(self):
    assert apply_speed_limit_cap(140, 120, 0, enabled=True) == 120
    assert apply_speed_limit_cap(110, 120, 0, enabled=True) == 110

  def test_unknown_limit_no_cap(self):
    assert apply_speed_limit_cap(140, 0, 0, enabled=True) == 140

  def test_offsets(self):
    assert apply_speed_limit_cap(140, 120, -10, enabled=True) == 110
    assert apply_speed_limit_cap(140, 120, 5, enabled=True) == 125

  def test_offset_clamped(self):
    assert clamp_offset_kph(50) == 20
    assert clamp_offset_kph(-50) == -20
    assert clamp_offset_kph("bad") == 0
    assert clamp_offset_kph(None) == 0
    assert apply_speed_limit_cap(140, 100, -20, enabled=True) == 80

  def test_min_cap_floor(self):
    assert speed_limit_cap_kph(30, -20) == 20.0
    assert speed_limit_cap_kph(0, 0) == 0.0

  def test_over_limit_display(self):
    assert not over_speed_limit(120 / 3.6, 120)
    assert over_speed_limit(125 / 3.6, 120)
    assert not over_speed_limit(150 / 3.6, 0)


class TestLaneAndAdvisory:
  # lane lines: [outer left, left, right, outer right]; +y left
  def test_lane_to_right_outer_line(self):
    assert lane_exists_to_right([0.1, 0.9, 0.9, 0.8], [5.4, 1.8, -1.8, -5.4])

  def test_no_lane_to_right(self):
    assert not lane_exists_to_right([0.1, 0.9, 0.9, 0.1], [5.4, 1.8, -1.8, -5.0], road_edge_y0=-2.6)

  def test_right_line_not_visible_but_outer_line_visible(self):
    # Faded inner line, confident outer line: a lane to the right still exists.
    assert lane_exists_to_right([0.1, 0.9, 0.2, 0.8], [5.4, 1.8, -1.8, -5.4])

  def test_unmarked_narrow_road_has_no_right_lane(self):
    assert not lane_exists_to_right([0.05, 0.05, 0.05, 0.05], [0.0, 0.0, 0.0, 0.0], road_edge_y0=-2.2)

  def test_short_inputs(self):
    assert not lane_exists_to_right([], [])
    assert not lane_exists_to_right([0.9, 0.9], [1.0])

  def test_advisory_slow_on_highway_with_right_lane(self):
    assert keep_right_advisory(120, 90 / 3.6, True)

  def test_advisory_not_when_near_limit(self):
    assert not keep_right_advisory(120, 110 / 3.6, True)

  def test_advisory_not_in_right_lane(self):
    assert not keep_right_advisory(120, 90 / 3.6, False)

  def test_advisory_not_on_urban_road(self):
    assert not keep_right_advisory(80, 50 / 3.6, True)

  def test_advisory_not_low_speed(self):
    assert not keep_right_advisory(120, 30 / 3.6, True)

  def test_advisory_suppressed_by_blinker(self):
    assert not keep_right_advisory(120, 90 / 3.6, True, left_blinker=True)
    assert not keep_right_advisory(120, 90 / 3.6, True, right_blinker=True)

  def test_debounce(self):
    d = AdvisoryDebounce(hold_s=4.0)
    assert not d.update(True, 0.0)
    assert not d.update(True, 3.9)
    assert d.update(True, 4.0)
    assert not d.update(False, 4.1)
    assert not d.update(True, 4.2)


class TestCurve:
  def test_stock(self):
    assert curve_params(False) == (CURVE_MAX_LAT_ACCEL_STOCK, CURVE_LOOKAHEAD_STOCK)

  def test_conservative_is_more_cautious(self):
    lat, look = curve_params(True)
    assert lat == CURVE_MAX_LAT_ACCEL_UAE < CURVE_MAX_LAT_ACCEL_STOCK
    assert look == CURVE_LOOKAHEAD_UAE > CURVE_LOOKAHEAD_STOCK


class TestTeslaCarStateCan:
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

  @pytest.mark.parametrize("fused,vision,units_kph,expected", [
    (120, 0, True, 120.0),
    (0, 80, True, 80.0),
    (100, 110, True, 100.0),
    (0, 0, True, 0.0),
    (155, 155, True, 0.0),
    (155, 40, True, 40.0),
    (60, 60, False, 60 * 1.609344),
  ])
  def test_decode(self, fused, vision, units_kph, expected):
    pytest.importorskip("opendbc.car.tesla.carstate")
    assert self._run(fused, vision, units_kph) == pytest.approx(expected)
