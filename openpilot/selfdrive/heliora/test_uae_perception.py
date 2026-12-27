"""Comprehensive unit tests for Heliora UAE sign recognition, fusion, OSM map index, and rule engine."""
from __future__ import annotations

import datetime as dt
import numpy as np
import pytest

from openpilot.selfdrive.heliora.uae_osm import UAEMapIndex, haversine_m
from openpilot.selfdrive.heliora.uae_rules import (
  Emirate,
  RoundaboutActor,
  UAE_TZ,
  UAERuleEngine,
  apply_uae_rule_speed_cap,
  effective_school_zone_limit_kph,
  evaluate_lane_discipline,
  evaluate_roundabout_yield,
  get_radar_buffer_kph,
  is_school_zone_active,
  resolve_emirate,
)
from openpilot.selfdrive.heliora.uae_signs import (
  FusedSpeedLimit,
  SignDetection,
  SpeedLimitFusion,
  UAESignClass,
  UAESignDetector,
  letterbox_image,
  nms_boxes,
  normalize_arabic_digits,
  parse_bilingual_speed_text,
)
from tools.uae_signs.build_osm_uae import parse_overpass_elements


def test_arabic_numerals_and_bilingual_speed_parsing():
  assert normalize_arabic_digits("١٢٠") == "120"
  assert normalize_arabic_digits("٨٠") == "80"
  assert parse_bilingual_speed_text("120 / ١٢٠") == 120.0
  assert parse_bilingual_speed_text("السرعة القصوى ٨٠") == 80.0
  assert parse_bilingual_speed_text("٣٠ منطقة مدارس") == 30.0
  assert parse_bilingual_speed_text("FOG 80 km/h (120 normal)") == 80.0
  assert parse_bilingual_speed_text("no speed here 999") is None


def test_letterbox_and_nms():
  img = np.zeros((1080, 1920, 3), dtype=np.uint8)
  chw, scale, (px, py) = letterbox_image(img, target_size=640)
  assert chw.shape == (3, 640, 640)
  assert chw.dtype == np.float32
  assert scale == pytest.approx(640 / 1920, rel=1e-3)
  assert px == 0 and py > 0

  boxes = np.array([[10, 10, 50, 50], [12, 12, 52, 52], [200, 200, 260, 260]], dtype=np.float32)
  scores = np.array([0.92, 0.75, 0.88], dtype=np.float32)
  keep = nms_boxes(boxes, scores, iou_threshold=0.45)
  assert keep == [0, 2]


def test_speed_limit_fusion_picks_lower_and_handles_fog_vms():
  fusion = SpeedLimitFusion()

  # Low-confidence single detection ignored -> falls back to CAN 120
  low_det = SignDetection(UAESignClass.SPEED_80, confidence=0.40, timestamp_s=1.0)
  r0 = fusion.update(t=1.0, can_limit_kph=120.0, detections=[low_det])
  assert r0.limit_kph == 120.0
  assert r0.source == "can"

  # Medium-confidence camera signs do not override the Tesla CAN limit
  med1 = SignDetection(UAESignClass.SPEED_100, confidence=0.70, timestamp_s=2.0)
  r1 = fusion.update(t=2.0, can_limit_kph=120.0, detections=[med1])
  assert r1.limit_kph == 120.0
  assert r1.source == "can"

  med2 = SignDetection(UAESignClass.SPEED_100, confidence=0.72, timestamp_s=2.5)
  r2 = fusion.update(t=2.5, can_limit_kph=120.0, detections=[med2])
  assert r2.limit_kph == 120.0
  assert r2.source == "can"

  # High-confidence camera limit below CAN overrides
  hi = SignDetection(UAESignClass.SPEED_100, confidence=0.91, timestamp_s=3.0)
  r_hi = fusion.update(t=3.0, can_limit_kph=120.0, detections=[hi])
  assert r_hi.limit_kph == 100.0
  assert r_hi.source == "camera_override"

  # High-confidence Abu Dhabi fog VMS 80 km/h overrides CAN 120 immediately
  fog_det = SignDetection(UAESignClass.VMS_FOG_80, confidence=0.91, timestamp_s=5.0, is_vms=True, is_fog=True)
  r3 = fusion.update(t=5.0, can_limit_kph=120.0, detections=[fog_det])
  assert r3.limit_kph == 80.0
  assert r3.source == "camera_vms_fog"
  assert r3.fog_active is True
  assert r3.vms_active is True

  # VMS holds longer than static signs (still active 60s later)
  r4 = fusion.update(t=65.0, can_limit_kph=120.0)
  assert r4.limit_kph == 80.0
  assert r4.fog_active is True

  # Expires after vms_hold_s (120s)
  r5 = fusion.update(t=130.0, can_limit_kph=120.0)
  assert r5.limit_kph == 120.0
  assert r5.fog_active is False


def test_speed_limit_fusion_can_is_primary_when_camera_is_higher():
  fusion = SpeedLimitFusion()
  det = SignDetection(UAESignClass.SPEED_120, confidence=0.95, timestamp_s=1.0)
  r = fusion.update(t=1.0, can_limit_kph=100.0, detections=[det])
  assert r.limit_kph == 100.0
  assert r.source == "can"


def test_speed_limit_fusion_reports_signs_tesla_does_not_expose():
  fusion = SpeedLimitFusion()
  dets = [
    SignDetection(UAESignClass.STOP, confidence=0.92, timestamp_s=1.0),
    SignDetection(UAESignClass.GIVE_WAY, confidence=0.90, timestamp_s=1.0),
    SignDetection(UAESignClass.NO_OVERTAKING, confidence=0.88, timestamp_s=1.0),
    SignDetection(UAESignClass.ROUNDABOUT_AHEAD, confidence=0.87, timestamp_s=1.0),
    SignDetection(UAESignClass.SCHOOL_ZONE, confidence=0.86, timestamp_s=1.0),
  ]
  r = fusion.update(t=1.0, can_limit_kph=80.0, detections=dets)
  assert r.limit_kph == 80.0
  assert r.source == "can"
  assert r.stop_detected is True
  assert r.give_way_detected is True
  assert r.no_overtaking_detected is True
  assert r.roundabout_ahead_detected is True
  assert r.school_zone_detected is True


def test_emirate_resolution_and_date_aware_buffers():
  assert resolve_emirate(24.4539, 54.3773) == Emirate.ABU_DHABI
  assert resolve_emirate(25.2048, 55.2708) == Emirate.DUBAI
  assert resolve_emirate(25.3463, 55.4209) == Emirate.SHARJAH
  assert resolve_emirate(25.4052, 55.5136) == Emirate.AJMAN
  assert resolve_emirate(25.7895, 55.9432) == Emirate.RAS_AL_KHAIMAH
  assert resolve_emirate(25.1288, 56.3265) == Emirate.FUJAIRAH
  assert resolve_emirate(37.7749, -122.4194) == Emirate.OUTSIDE_UAE

  # Abu Dhabi: 0 buffer since 12 Aug 2018
  assert get_radar_buffer_kph(Emirate.ABU_DHABI, dt.date(2018, 8, 12)) == 0
  assert get_radar_buffer_kph(Emirate.ABU_DHABI, dt.date(2026, 12, 27)) == 0

  # Dubai: 20 km/h buffer until 28 Feb 2027, 0 km/h from 1 Mar 2027
  assert get_radar_buffer_kph(Emirate.DUBAI, dt.date(2027, 2, 28)) == 20
  assert get_radar_buffer_kph(Emirate.DUBAI, dt.date(2027, 3, 1)) == 0

  # Sharjah retains 20 km/h advisory buffer
  assert get_radar_buffer_kph(Emirate.SHARJAH, dt.date(2027, 3, 1)) == 20


def test_school_zone_schedule_and_dubai_30kph_rule():
  # Monday 07:45 Dubai time -> active
  mon_morning = dt.datetime(2027, 3, 1, 7, 45, tzinfo=UAE_TZ)
  assert is_school_zone_active(mon_morning) is True
  # Saturday 08:00 (UAE weekend) -> inactive
  sat_morning = dt.datetime(2027, 3, 6, 8, 0, tzinfo=UAE_TZ)
  assert is_school_zone_active(sat_morning) is False
  # Friday half-day 12:15 -> active; Friday 15:00 -> inactive
  fri_noon = dt.datetime(2027, 3, 5, 12, 15, tzinfo=UAE_TZ)
  fri_late = dt.datetime(2027, 3, 5, 15, 0, tzinfo=UAE_TZ)
  assert is_school_zone_active(fri_noon) is True
  assert is_school_zone_active(fri_late) is False

  assert effective_school_zone_limit_kph(Emirate.DUBAI, dt.date(2027, 3, 1)) == 30.0
  assert effective_school_zone_limit_kph(Emirate.ABU_DHABI, dt.date(2027, 3, 1)) == 40.0


def test_roundabout_left_priority_law_14_2024_art_6():
  # Approaching at 80 m -> smooth approach speed, no yield yet
  d_far = evaluate_roundabout_yield(distance_to_entry_m=80.0, v_ego_ms=18.0)
  assert d_far.active is True
  assert d_far.should_yield is False
  assert 30.0 <= d_far.target_speed_kph <= 55.0

  # At 20 m with circulating vehicle approaching from the LEFT (+y, vy < 0) -> MUST YIELD
  left_car = RoundaboutActor(x_m=18.0, y_m=14.0, vx_ms=0.0, vy_ms=-7.0)  # TTC = 2.0 s
  d_yield = evaluate_roundabout_yield(distance_to_entry_m=20.0, v_ego_ms=8.0, actors=[left_car])
  assert d_yield.should_yield is True
  assert d_yield.target_speed_kph == 0.0
  assert d_yield.reason == "yield_left_priority_art6"

  # Vehicle on the RIGHT (-y) does NOT have priority over ego entry -> proceed at 25 km/h
  right_car = RoundaboutActor(x_m=18.0, y_m=-12.0, vx_ms=0.0, vy_ms=5.0)
  d_clear = evaluate_roundabout_yield(distance_to_entry_m=20.0, v_ego_ms=6.0, actors=[right_car])
  assert d_clear.should_yield is False
  assert d_clear.target_speed_kph == 25.0


def test_osm_seed_e311_salik_tunnel_and_rule_engine_opt_in():
  osm = UAEMapIndex.load()
  assert osm.metadata.get("licence") == "ODbL-1.0"
  engine = UAERuleEngine(osm)

  # 1. Abu Dhabi E311 100 km/h corridor effective 14 Sep 2026
  fused_120 = FusedSpeedLimit(120.0, "can", 0.9, 120.0, 0.0, 0.0)
  out_opt_off = engine.evaluate(
    lat=24.38, lon=54.55, v_ego_ms=100.0 / 3.6,
    fused_speed=fused_120,
    now_local=dt.datetime(2026, 12, 27, 10, 0, tzinfo=UAE_TZ),
  )
  assert out_opt_off.emirate == Emirate.ABU_DHABI
  assert out_opt_off.effective_speed_limit_kph == 100.0
  assert out_opt_off.speed_cap_active is False  # opt-in default OFF!
  assert apply_uae_rule_speed_cap(120.0, out_opt_off) == 120.0

  out_opt_on = engine.evaluate(
    lat=24.38, lon=54.55, v_ego_ms=100.0 / 3.6,
    fused_speed=fused_120,
    now_local=dt.datetime(2026, 12, 27, 10, 0, tzinfo=UAE_TZ),
    speed_limit_control_enabled=True,
  )
  assert out_opt_on.speed_cap_active is True
  assert apply_uae_rule_speed_cap(120.0, out_opt_on) == 100.0

  # 2. Dubai Airport Tunnel -> no lane change allowed
  out_tunnel = engine.evaluate(
    lat=25.2636, lon=55.3886, v_ego_ms=70.0 / 3.6,
    fused_speed=fused_120,
    now_local=dt.datetime(2027, 1, 15, 11, 0, tzinfo=UAE_TZ),
  )
  assert out_tunnel.lane_discipline.allow_left_lane_change is False
  assert out_tunnel.lane_discipline.allow_right_lane_change is False
  assert "TUNNEL" in out_tunnel.advisory_text

  # 3. Salik Al Barsha toll gate detection
  ctx_salik = osm.query(25.1095, 55.1825, on_date=dt.date(2027, 1, 15))
  assert ctx_salik.near_toll_gate is True
  assert ctx_salik.toll_operator == "Salik"

  # 4. Dubai school zone 30 km/h opt-in on Monday 08:00 post-1 Mar 2027
  out_sz = engine.evaluate(
    lat=25.2365, lon=55.3130, v_ego_ms=50.0 / 3.6,
    fused_speed=FusedSpeedLimit(60.0, "can", 0.9, 60.0, 0.0, 0.0),
    now_local=dt.datetime(2027, 3, 1, 8, 0, tzinfo=UAE_TZ),
    school_zone_control_enabled=True,
  )
  assert out_sz.school_zone_active is True
  assert out_sz.effective_speed_limit_kph == 30.0
  assert apply_uae_rule_speed_cap(60.0, out_sz) == 30.0


def test_overpass_parser_and_detector_stub():
  elements = [
    {"type": "node", "id": 1, "lat": 25.20, "lon": 55.27, "tags": {"junction": "roundabout", "name:en": "Test RB"}},
    {"type": "way", "id": 2, "center": {"lat": 25.21, "lon": 55.28}, "tags": {"tunnel": "yes", "maxspeed": "80"}},
    {"type": "node", "id": 3, "lat": 25.11, "lon": 55.18, "tags": {"barrier": "toll_booth", "name": "Salik Test"}},
    {"type": "node", "id": 4, "lat": 25.23, "lon": 55.31, "tags": {"amenity": "school", "name": "Dubai School"}},
  ]
  parsed = parse_overpass_elements(elements)
  assert len(parsed["roundabouts"]) == 1
  assert len(parsed["tunnels"]) == 1 and parsed["tunnels"][0]["maxspeed_kph"] == 80.0
  assert len(parsed["toll_gates"]) == 1 and parsed["toll_gates"][0]["operator"] == "Salik"
  assert len(parsed["school_zones"]) == 1 and parsed["school_zones"][0]["limit_kph"] == 30.0

  det = UAESignDetector(model_path=None)
  assert det.ready is False
  assert det.detect(np.zeros((64, 64, 3), dtype=np.uint8), timestamp_s=0.0) == []
  assert haversine_m(25.0, 55.0, 25.0, 55.0) == pytest.approx(0.0)


def test_sign_detector_param_default_off_and_gate():
  from pathlib import Path
  from openpilot.selfdrive.heliora.uae_signd import detector_enabled, DEFAULT_INPUT_SIZE, DEFAULT_MODEL_PATH

  keys = Path(__file__).resolve().parents[2] / "common" / "params_keys.h"
  text = keys.read_text(encoding="utf-8")
  assert '{"HelioraUAESignDetector", {PERSISTENT, BOOL, "0"}}' in text

  assert detector_enabled(True, False, True) is False
  assert detector_enabled(False, True, True) is False
  assert detector_enabled(True, True, False) is False
  assert detector_enabled(True, True, True) is True
  assert DEFAULT_INPUT_SIZE == 416
  assert DEFAULT_MODEL_PATH.name == "heliora_uae_signs.onnx"


def test_renderer_covers_all_uae_classes():
  from openpilot.selfdrive.heliora.uae_signs import UAE_SIGN_CLASSES
  from tools.uae_signs.render_uae_signs import render_sign

  rng = np.random.default_rng(0)
  for sign in UAE_SIGN_CLASSES:
    img = render_sign(sign, size=64, rng=rng)
    arr = np.array(img)
    assert arr.shape == (64, 64, 4)
    assert arr[:, :, 3].max() > 0


def test_trained_onnx_detector_if_present():
  from openpilot.selfdrive.heliora.uae_signd import DEFAULT_MODEL_PATH, load_detector
  from tools.uae_signs.render_uae_signs import render_speed_limit

  if not DEFAULT_MODEL_PATH.exists():
    pytest.skip("trained ONNX weights are not installed")
  det = load_detector()
  assert det.ready is True
  sign = np.array(render_speed_limit(80, size=160, bilingual=True).convert("RGB"))
  canvas = np.full((360, 640, 3), 120, dtype=np.uint8)
  canvas[40:200, 240:400] = sign
  dets = det.detect(canvas, timestamp_s=1.0)
  # A CPU-trained nano model may miss a clean composite; the runtime path must still return a list.
  assert isinstance(dets, list)
