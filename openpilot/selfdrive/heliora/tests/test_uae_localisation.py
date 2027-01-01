"""UAE conventions: sign text in both scripts, km/h limits, school hours, and right-hand roundabouts."""
import datetime as dt
import math
import unittest
import unittest.mock
from types import SimpleNamespace
from typing import Any

import openpilot.cereal.messaging as messaging
from openpilot.selfdrive.heliora.fsd_parity import FSDInputs, FSDPlanner
from openpilot.selfdrive.heliora.fsd_runtime import FSDRuntime
from openpilot.selfdrive.heliora.uae import decode_tesla_speed_limit, resolve_uae_speed_limit_kph, snap_to_posted_kph
from openpilot.selfdrive.heliora.uae_osm import UAEMapIndex
from openpilot.selfdrive.heliora.uae_roundabout import YIELD_DECEL_MAX, Phase, RoundaboutAdvice, RoundaboutMonitor, actors_from_tracks
from openpilot.selfdrive.heliora.uae_rules import UAE_TZ, Emirate, RoundaboutActor, active_school_limit_kph, evaluate_roundabout_yield
from openpilot.selfdrive.heliora.uae_sign_text import SignKind, read_sign_text
from openpilot.selfdrive.heliora.uae_signs import parse_bilingual_speed_text

DT = 0.05
SCHOOL_HOURS = dt.datetime(2027, 1, 4, 7, 30, tzinfo=UAE_TZ)  # a Monday
NIGHT = dt.datetime(2027, 1, 4, 23, 0, tzinfo=UAE_TZ)


class TestSignText(unittest.TestCase):
  def test_limits_for_this_car(self):
    for text, limit in (
      ("120 / ١٢٠", 120), ("السرعة القصوى ٨٠", 80), ("SPEED LIMIT 100 km/h", 100), ("ضباب ٨٠ كم/س", 80), ("٣٠ منطقة مدارس", 30),
      ("MIN 60 MAX 120", 120), ("الحد الأدنى ٦٠ الحد الأقصى ١٢٠", 120), ("CARS 120 TRUCKS 80", 120), ("120 TRUCKS 80", 120),
      ("CARS 80 TRUCKS 80", 80), ("School 200 m ٣٠", 30), ("أعمال طرق 60 كم/ساعة 1.5 كم", 60),
      # numbers that are not a limit for this car
      ("الحد الأدنى ٦٠", None), ("MINIMUM 80", None), ("للشاحنات ٨٠ / TRUCKS 80", None), ("80 TRUCKS", None), ("TRUCKS MAX 80", None),
      ("رادار 100 م", None), ("مخرج ٤٠ EXIT 40", None), ("SALIK 2 km", None), ("200", None), ("", None),
    ):
      with self.subTest(text):
        self.assertEqual(parse_bilingual_speed_text(text), limit)

  def test_other_values(self):
    sign = read_sign_text("مخرج ٤١ EXIT 41 500 m")
    self.assertEqual((sign.kind, sign.exit_number, sign.distance_m), (SignKind.EXIT, "41", 500.0))
    self.assertEqual(read_sign_text("الحد الأدنى ٦٠").min_kph, 60.0)
    self.assertEqual(read_sign_text("للشاحنات ٨٠").truck_limit_kph, 80.0)
    self.assertEqual(read_sign_text("الدوار ١٫٥ كم").distance_m, 1500.0)

  def test_kind_is_the_same_in_both_languages(self):
    for kind, arabic, english in (
      (SignKind.STOP, "قف", "STOP"), (SignKind.GIVE_WAY, "أفسح الطريق", "GIVE WAY"), (SignKind.NO_OVERTAKING, "ممنوع التجاوز", "No overtaking"),
      (SignKind.SCHOOL, "المدرسة", "SCHOOL"), (SignKind.ROUNDABOUT, "الدوّار", "Roundabout"), (SignKind.ROADWORKS, "أعمال طرق", "ROAD WORKS"),
      (SignKind.TUNNEL, "نفق", "TUNNEL"), (SignKind.TOLL, "بوابة سالك", "SALIK"), (SignKind.SPEED_CAMERA, "رادار", "RADAR"),
    ):
      with self.subTest(kind):
        self.assertEqual((read_sign_text(arabic).kind, read_sign_text(english).kind), (kind, kind))

  def test_every_posted_limit_is_read(self):
    for kph in (20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 160):
      with self.subTest(kph):
        sign = read_sign_text(f"{kph}")
        self.assertEqual((sign.kind, sign.limit_kph), (SignKind.MAX_SPEED, float(kph)))
    for value in (10, 19, 45, 85, 119, 121, 150, 200):  # not posted in the UAE, so a misread
      with self.subTest(value):
        self.assertEqual(read_sign_text(f"MAX {value}"), read_sign_text(""))

  def test_hours_and_route_numbers_are_not_limits(self):
    for text, limit in (
      ("SCHOOL 40 07:30 - 08:30", 40.0), ("مدرسة ٤٠ ٠٧:٣٠", 40.0), ("SCHOOL 12:30 - 14:30", 0.0),
      ("E30 ABU DHABI", 0.0), ("E 40", 0.0), ("D-80 طريق", 0.0), ("E11 120", 120.0),
    ):
      with self.subTest(text):
        self.assertEqual(read_sign_text(text).limit_kph, limit)

  def test_min_max_and_truck_values_stay_apart(self):
    for text, values in (  # car limit, minimum, truck limit
      ("MIN 60 MAX 120", (120.0, 60.0, 0.0)), ("CARS 120 TRUCKS 80", (120.0, 0.0, 80.0)), ("TRUCKS MAX 80 CARS MAX 120", (120.0, 0.0, 80.0)),
      ("MIN 60 60", (0.0, 60.0, 0.0)), ("TRUCKS 80 / شاحنات ٨٠ 80", (0.0, 0.0, 80.0)), ("80 100", (80.0, 0.0, 0.0)),
    ):
      with self.subTest(text):
        sign = read_sign_text(text)
        self.assertEqual((sign.limit_kph, sign.min_kph, sign.truck_limit_kph), values)

  def test_a_sign_without_numbers_sets_nothing(self):
    for text in ("", "   ", "STOP", "قف", "EXIT"):
      with self.subTest(text):
        sign = read_sign_text(text)
        self.assertEqual((sign.limit_kph, sign.min_kph, sign.truck_limit_kph, sign.distance_m, sign.exit_number), (0.0, 0.0, 0.0, 0.0, ""))
    self.assertEqual(read_sign_text(None).kind, SignKind.UNKNOWN)  # OCR found nothing

  def test_kind_keeps_its_limit(self):
    for text, kind, limit in (("FOG 80 km/h", SignKind.FOG, 80.0), ("ROAD WORKS 60", SignKind.ROADWORKS, 60.0), ("NO OVERTAKING", SignKind.NO_OVERTAKING, 0.0),
                              ("MIN 60", SignKind.UNKNOWN, 0.0), ("41B EXIT", SignKind.EXIT, 0.0)):
      with self.subTest(text):
        self.assertEqual((read_sign_text(text).kind, read_sign_text(text).limit_kph), (kind, limit))
    self.assertEqual(read_sign_text("41B EXIT").exit_number, "41B")

  def test_english_words_do_not_match_inside_others(self):
    self.assertEqual(read_sign_text("STOPOVER HOTEL").kind, SignKind.UNKNOWN)


class TestPostedLimits(unittest.TestCase):
  def test_mph_rounding_is_undone(self):
    self.assertEqual([snap_to_posted_kph(v) for v in (120.7, 119.7, 80.47, 96.56)], [120.0, 120.0, 80.0, 96.56])
    self.assertEqual(decode_tesla_speed_limit(75, False), 120.0)
    self.assertEqual(resolve_uae_speed_limit_kph(155.0, 155.0, 74.4, 0), 120.0)

  def test_school_zone_needs_school_hours_and_a_school_street(self):
    limit = lambda now, posted, kph, emirate=Emirate.DUBAI: active_school_limit_kph(emirate, now, 40.0, posted, kph / 3.6)  # noqa: E731
    self.assertEqual(limit(SCHOOL_HOURS, 40.0, 50.0), 40.0)
    self.assertEqual(limit(SCHOOL_HOURS.replace(month=3, day=1), 40.0, 50.0), 30.0)  # Dubai from 1 Mar 2027
    self.assertEqual(limit(NIGHT, 40.0, 50.0), 0.0)
    self.assertEqual(limit(SCHOOL_HOURS, 100.0, 60.0), 0.0)  # highway beside the school
    self.assertEqual(limit(SCHOOL_HOURS, 0.0, 110.0), 0.0)
    self.assertEqual(limit(NIGHT.replace(year=1970), 40.0, 50.0), 40.0)  # clock not set yet

  def test_only_mph_rounding_is_snapped(self):
    self.assertEqual([snap_to_posted_kph(v) for v in (79.0, 81.0, 78.9, 81.1, 0.0)], [80.0, 80.0, 78.9, 81.1, 0.0])
    self.assertEqual(decode_tesla_speed_limit(50, False), 80.0)
    self.assertEqual(decode_tesla_speed_limit(75, True), 75.0)  # already km/h

  def test_school_zone_road_and_speed_boundaries(self):
    limit = lambda posted, kph: active_school_limit_kph(Emirate.DUBAI, SCHOOL_HOURS, 40.0, posted, kph / 3.6)  # noqa: E731
    self.assertEqual([limit(p, 50.0) for p in (40.0, 60.0, 61.0, 80.0)], [40.0, 40.0, 0.0, 0.0])
    self.assertEqual(limit(60.0, 110.0), 40.0)  # a posted street stays a street, however fast the car is
    self.assertEqual([limit(0.0, v) for v in (0.0, 74.0, 76.0)], [40.0, 40.0, 0.0])  # limit unknown: judge by speed

  def test_school_zone_message(self):
    out = FSDPlanner().update(FSDInputs(v_ego=10.0, school_zone=True, school_zone_kph=40.0))
    self.assertEqual(out.advisory, "School zone 40 km/h")
    self.assertAlmostEqual(FSDPlanner().update(FSDInputs(v_ego=10.0, school_zone=True)).v_cap_ms * 3.6, 30.0)  # limit unknown: the lowest

  def test_school_zone_slows_gently(self):
    out = FSDPlanner().update(FSDInputs(v_ego=60 / 3.6, school_zone=True, school_zone_kph=40.0))
    self.assertAlmostEqual(out.v_cap_ms * 3.6, 40.0)
    self.assertGreaterEqual(out.a_target, -0.8)

def from_left(d):
  return [RoundaboutActor(x_m=d + 5.0, y_m=12.0, vx_ms=0.0, vy_ms=-7.0)]


def at_line(d, v, actors, mon=None, posted=60.0):
  """Advice at distance d for a car that drove the last 30 m straight at the roundabout."""
  mon = mon or RoundaboutMonitor()
  steps = int(30.0 / (v * DT))
  for i in range(steps, 0, -1):
    mon.update((steps - i) * DT, v, d + i * v * DT, posted_kph=posted)
  return mon.update(steps * DT, v, d, actors, posted_kph=posted)


def approach(v_kph, actors=lambda d, t: [], closing=1.0, posted=60.0, start=150.0, inside_m=60.0, obey=True):
  """Drive a point car at a mapped roundabout. Distance is 0 for inside_m meters, then grows again."""
  mon, t, s, v = RoundaboutMonitor(), 0.0, 0.0, v_kph / 3.6
  log = []
  while t < 120.0:
    d = start - s * closing
    d = d if d > 0.0 else max(0.0, -d - inside_m)
    if s > start / closing and d > 80.0:
      break
    adv = mon.update(t, v, d, actors(d, t), posted_kph=posted)
    log.append(SimpleNamespace(t=t, s=s, d=d, v=v, adv=adv))
    if obey:
      v = max(0.0, min(v_kph / 3.6, v + min(1.5, adv.a_max) * DT))
    s += v * DT
    t += DT
  return log


class TestRoundabout(unittest.TestCase):
  def test_clear_entry(self):
    log = approach(60.0)
    phases = list(dict.fromkeys(e.adv.phase for e in log))
    self.assertEqual(phases, [Phase.NONE, Phase.APPROACH, Phase.INSIDE, Phase.LEAVING])
    self.assertGreaterEqual(min(e.adv.a_max for e in log), -1.5)
    entry = next(e for e in log if e.adv.phase == Phase.INSIDE)
    self.assertLess(entry.v * 3.6, 30.0)
    self.assertFalse(any(e.adv.should_stop for e in log))

  def test_waits_for_traffic_from_the_left_then_goes(self):
    log = approach(50.0, actors=lambda d, t: from_left(d) if t < 30.0 else [])
    stopped = [e for e in log if e.v < 0.1]
    self.assertTrue(stopped)
    self.assertGreater(min(e.d for e in stopped), 0.0)  # before the entry line
    self.assertGreaterEqual(min(e.adv.a_max for e in log), -YIELD_DECEL_MAX)
    self.assertGreaterEqual(next(e.t for e in log if e.t > 25.0 and e.v > 0.1), 31.0)  # not into a gap that just opened
    self.assertIn(Phase.LEAVING, {e.adv.phase for e in log})

  def test_slows_late_and_enters_at_a_sensible_speed(self):
    log = approach(60.0, start=150.0)
    first = next(e for e in log if e.adv.a_max < 0.0)
    self.assertTrue(100.0 < first.d < 135.0, first.d)  # the distance needed at 1 m/s2, not the whole 150 m
    entry = next(e for e in log if e.adv.phase == Phase.INSIDE)
    self.assertTrue(20.0 < entry.v * 3.6 < 28.0, entry.v * 3.6)

  def test_stops_short_of_the_line_and_stays_there(self):
    log = approach(50.0, actors=lambda d, t: from_left(d) if t < 40.0 else [])
    held = [e for e in log if 30.0 < e.t < 40.0]
    self.assertTrue(all(e.adv.phase == Phase.YIELD and e.adv.should_stop and e.adv.a_max <= 0.0 for e in held))
    self.assertTrue(0.5 < held[0].d < 6.0, held[0].d)
    self.assertFalse(any(e.adv.should_stop for e in log if e.v > 0.5))

  def test_yield_braking_matches_the_room_left(self):
    for d, v, expected in ((22.0, 8.0, -1.6), (12.0, 6.0, -1.8), (5.0, 9.0, -YIELD_DECEL_MAX), (1.0, 3.0, -YIELD_DECEL_MAX)):
      with self.subTest(d=d, v=v):
        adv = at_line(d, v, from_left(d))
        self.assertEqual(adv.phase, Phase.YIELD)
        self.assertAlmostEqual(adv.a_max, expected, places=2)

  def test_yields_only_near_the_entry(self):
    self.assertEqual(at_line(36.0, 8.0, from_left(36.0)).phase, Phase.APPROACH)
    self.assertEqual(at_line(34.0, 8.0, from_left(34.0)).phase, Phase.YIELD)

  def test_two_roundabouts_close_together(self):
    """The map reports the nearest one, so between them the distance rises and falls but is never inf."""
    for gap in (60.0, 120.0, 250.0):
      with self.subTest(gap):
        mon, phases, first_yield, s, t = RoundaboutMonitor(), [], None, 0.0, 0.0
        while s < 260.0 + gap:
          d = min(max(0.0, abs(s - c) - 20.0) for c in (150.0, 190.0 + gap))
          adv = mon.update(t, 10.0, d, from_left(d) if s > 200.0 else [])
          phases += [adv.phase] if not phases or phases[-1] != adv.phase else []
          first_yield = d if first_yield is None and adv.phase == Phase.YIELD else first_yield
          s, t = s + 10.0 * DT, t + DT
        self.assertEqual(phases[:4], [Phase.NONE, Phase.APPROACH, Phase.INSIDE, Phase.LEAVING])
        self.assertEqual(phases[-3:], [Phase.YIELD, Phase.INSIDE, Phase.LEAVING])
        assert first_yield is not None
        self.assertGreater(first_yield, 34.0 if gap > 100.0 else 8.0)  # in a short gap the heading is only clear close to the entry

  def test_losing_the_position_forgets_the_roundabout(self):
    mon = RoundaboutMonitor()
    self.assertEqual(at_line(20.0, 8.0, from_left(20.0), mon).phase, Phase.YIELD)
    self.assertEqual(mon.update(100.0, 8.0, math.inf), RoundaboutAdvice())
    for i in range(20):  # 8 m further, not enough to know the heading again
      self.assertEqual(mon.update(100.0 + i * DT, 8.0, 20.0 - i * 0.4), RoundaboutAdvice())

  def test_a_gap_in_time_is_not_distance_driven(self):
    mon = RoundaboutMonitor()
    mon.update(0.0, 15.0, 100.0)
    self.assertEqual(mon.update(60.0, 15.0, 85.0).phase, Phase.NONE)  # a stalled process, not 900 m of road

  def test_becoming_a_main_road_ends_the_approach(self):
    for kw in ({"v_ego": 26.0}, {"posted_kph": 100.0}):
      with self.subTest(kw):
        mon = RoundaboutMonitor()
        self.assertEqual(at_line(60.0, 15.0, [], mon).phase, Phase.APPROACH)
        args: dict[str, Any] = {"t": 100.0, "v_ego": 15.0, "distance_m": 59.0} | kw
        self.assertEqual(mon.update(**args), RoundaboutAdvice())
    mon = RoundaboutMonitor()
    self.assertEqual(at_line(60.0, 24.0, [], mon, posted=80.0).phase, Phase.APPROACH)  # just under both limits

  def test_never_yields_inside(self):
    log = approach(40.0, actors=lambda d, t: from_left(d) if d <= 0.0 else [])
    self.assertNotIn(Phase.YIELD, {e.adv.phase for e in log})
    self.assertFalse(evaluate_roundabout_yield(0.0, 7.0, from_left(0.0), inside=True).should_yield)

  def test_passing_by_does_nothing(self):
    for name, kw in (("fast road", {"v_kph": 110.0}), ("highway limit", {"v_kph": 80.0, "posted": 100.0}), ("side road", {"v_kph": 60.0, "closing": 0.4})):
      with self.subTest(name):
        self.assertTrue(all(math.isinf(e.adv.a_max) for e in approach(actors=lambda d, t: from_left(d), **kw)))

  def test_driving_away_does_nothing(self):
    mon = RoundaboutMonitor()
    for i in range(400):
      self.assertEqual(mon.update(i * DT, 10.0, 5.0 + i * 0.5).a_max, math.inf)

  def test_actor_filter(self):
    msg = messaging.new_message("helioraObjectTracks").helioraObjectTracks
    msg.available = True
    base = {"class": "vehicle", "dRel": 15.0, "yRel": 10.0, "vLead": 0.0, "vLat": -6.0, "prob": 0.9}
    msg.tracks = [base, base | {"yRel": 0.8}, base | {"vLead": 14.0, "vLat": 0.0}, base | {"yRel": -10.0}, base | {"prob": 0.3},
                  base | {"class": "pedestrian"}, base | {"occluded": True}]
    self.assertEqual(len(actors_from_tracks(msg)), 1)
    msg.available = False
    self.assertEqual(actors_from_tracks(msg), [])
    self.assertEqual(actors_from_tracks(None), [])

  def test_actor_filter_limits(self):
    msg = messaging.new_message("helioraObjectTracks").helioraObjectTracks
    msg.available = True
    for change, counts in (
      ({}, True), ({"class": "cyclist"}, True), ({"prob": 0.56}, True), ({"prob": 0.54}, False), ({"yRel": 2.6}, True), ({"yRel": 2.4}, False),
      ({"vLead": 14.0, "vLat": -3.0}, True),   # crossing fast is circulating, not a parallel lane
      ({"vLead": 2.0, "vLat": 0.0}, True),     # waiting in the circle
      ({"vLead": 3.5, "vLat": 0.9}, False), ({"vLead": 3.5, "vLat": -1.1}, True),
    ):
      with self.subTest(change):
        msg.tracks = [{"class": "vehicle", "dRel": 15.0, "yRel": 10.0, "vLead": 0.0, "vLat": -6.0, "prob": 0.9} | change]
        self.assertEqual(len(actors_from_tracks(msg)), int(counts))


class TestRoundaboutEdges(unittest.TestCase):
  def test_stops_short_of_the_line_from_any_legal_speed(self):
    """A steady stream from the left, from standing starts to the fastest approach this applies to."""
    for v_kph in (20.0, 35.0, 50.0, 65.0, 80.0):
      with self.subTest(v_kph):
        log = approach(v_kph, actors=lambda d, t: from_left(d))
        self.assertLess(log[-1].v, 0.1)
        self.assertTrue(0.0 < log[-1].d < 6.0, log[-1].d)
        self.assertGreaterEqual(min(e.adv.a_max for e in log), -YIELD_DECEL_MAX)
        self.assertTrue(log[-1].adv.should_stop)

  def test_a_car_appearing_late_never_brakes_beyond_the_limit(self):
    for appears_at in (30.0, 15.0, 8.0, 3.0):
      with self.subTest(appears_at):
        log = approach(50.0, actors=lambda d, t, a=appears_at: from_left(d) if d < a else [])
        self.assertGreaterEqual(min(e.adv.a_max for e in log), -YIELD_DECEL_MAX)

  def test_flickering_track_keeps_yielding(self):
    """The detector drops out for up to 0.4 s at a time. The car must not creep into the circle in between."""
    log = approach(40.0, actors=lambda d, t: from_left(d) if t % 0.5 < 0.1 else [])
    self.assertLess(log[-1].v, 0.1)
    self.assertGreater(log[-1].d, 0.0)

  def test_gap_has_to_hold_before_moving_off(self):
    mon, t = RoundaboutMonitor(), 0.0
    for i in range(400):
      t = i * DT
      d = max(3.0, 60.0 - 8.0 * t)
      mon.update(t, 8.0 if d > 3.0 else 0.0, d, from_left(d))
    self.assertEqual(mon.phase, Phase.YIELD)
    self.assertEqual(mon.update(t + 1.4, 0.0, 3.0).phase, Phase.YIELD)
    self.assertEqual(mon.update(t + 1.6, 0.0, 3.0).phase, Phase.APPROACH)

  def test_traffic_is_ignored_until_it_matters(self):
    log = approach(50.0, actors=lambda d, t: from_left(d) if d > 36.0 else [])
    self.assertNotIn(Phase.YIELD, {e.adv.phase for e in log})

  def test_second_roundabout_after_the_first(self):
    mon = RoundaboutMonitor()
    seen = []
    t = 0.0
    for leg in range(2):
      for d in [80.0 - 0.5 * i for i in range(160)] + [0.0] * 40 + [0.5 * i for i in range(60)]:
        seen.append((leg, mon.update(t, 10.0, d).phase))
        t += DT
      mon.update(t, 10.0, math.inf)  # out of range of the first one
    for leg in range(2):
      phases = {p for n, p in seen if n == leg}
      self.assertLessEqual({Phase.APPROACH, Phase.INSIDE, Phase.LEAVING}, phases)

  def test_limits_of_what_counts_as_an_approach(self):
    for v_kph, posted, applies in ((88.0, 80.0, True), (92.0, 80.0, False), (60.0, 80.0, True), (60.0, 81.0, False), (60.0, 0.0, True)):
      with self.subTest((v_kph, posted)):
        log = approach(v_kph, posted=posted, obey=False)
        self.assertEqual(Phase.APPROACH in {e.adv.phase for e in log}, applies)

  def test_oblique_road(self):
    for closing, applies in ((0.8, True), (0.7, False)):
      self.assertEqual(Phase.APPROACH in {e.adv.phase for e in approach(50.0, closing=closing)}, applies)

  def test_needs_some_distance_to_tell_the_heading(self):
    log = approach(36.0)
    first = next(e for e in log if e.adv.phase == Phase.APPROACH)
    self.assertAlmostEqual(first.s, 20.0, delta=0.6)

  def test_numbers_the_driver_feels(self):
    """Written out on purpose: a change to any of these is a change to how the car behaves."""
    def yielding(d, v):
      mon = RoundaboutMonitor(phase=Phase.APPROACH)
      return mon.update(0.0, v, d, from_left(d))

    self.assertAlmostEqual(yielding(27.0, 10.0).a_max, -2.0, delta=1e-6)   # v^2 / (2 * 25 m), 2 m short of the line
    self.assertEqual(yielding(10.0, 10.0).a_max, -3.0)
    self.assertEqual(yielding(2.4, 1.0).a_max, -3.0)
    self.assertGreater(yielding(2.6, 1.0).a_max, -1.0)
    self.assertEqual([yielding(5.0, v).should_stop for v in (0.39, 0.41)], [True, False])
    self.assertEqual([yielding(d, 5.0).phase for d in (34.0, 36.0)], [Phase.YIELD, Phase.APPROACH])
    # Approach profile: 25 km/h at the line, 1 m/s^2 on the way there
    slow = RoundaboutMonitor._approach
    self.assertAlmostEqual(slow(25.0 / 3.6, 0.0), 0.0, delta=1e-6)
    self.assertAlmostEqual(slow(25.0 / 3.6 - 0.8, 2.0), 0.4, delta=1e-6)
    self.assertEqual(slow(25.0 / 3.6 - 1.2, 2.0), math.inf)
    self.assertAlmostEqual(slow(math.sqrt((25.0 / 3.6) ** 2 + 100.0), 52.0), -1.0, delta=1e-6)
    self.assertEqual(slow(30.0, 10.0), -1.5)

  def test_leaving_starts_fifteen_meters_out(self):
    mon = RoundaboutMonitor()
    for i in range(100):
      mon.update(i * DT, 10.0, max(0.0, 40.0 - 0.5 * i))
    self.assertEqual(mon.update(5.0, 10.0, 14.0).phase, Phase.INSIDE)
    self.assertEqual(mon.update(5.1, 10.0, 16.0).phase, Phase.LEAVING)

  def test_speeding_up_inside_keeps_the_circle(self):
    """Once inside, a fast lap or a wrong posted limit must not hand the priority back."""
    mon = RoundaboutMonitor(phase=Phase.INSIDE)
    self.assertEqual(mon.update(0.0, 26.0, 0.0, from_left(0.0), posted_kph=100.0).phase, Phase.INSIDE)

  def test_a_standing_car_far_away_is_free_to_go(self):
    self.assertGreater(RoundaboutMonitor._approach(0.0, 100.0), 0.0)
    self.assertGreater(RoundaboutMonitor._approach(0.0, 0.0), 0.0)

  def test_clock_jump_does_not_fake_a_drive(self):
    mon = RoundaboutMonitor()
    mon.update(0.0, 10.0, 50.0)
    self.assertEqual(mon.update(1000.0, 10.0, 49.0).phase, Phase.NONE)

  def test_actor_thresholds(self):
    def kept(**kw):
      base = {"class": "vehicle", "dRel": 15.0, "yRel": 10.0, "vLead": 0.0, "vLat": -6.0, "prob": 0.9}
      msg = messaging.new_message("helioraObjectTracks").helioraObjectTracks
      msg.available = True
      msg.tracks = [base | kw]
      return len(actors_from_tracks(msg)) == 1

    self.assertEqual(actors_from_tracks(None), [])
    self.assertTrue(kept(**{"class": "cyclist"}))
    self.assertFalse(kept(**{"class": "unknown"}))
    self.assertTrue(kept(prob=0.56) and not kept(prob=0.54))
    self.assertTrue(kept(yRel=2.6) and not kept(yRel=2.4))
    # Driving along beside us is parallel traffic. Slow, or moving across, it may be circulating.
    self.assertFalse(kept(vLead=3.5, vLat=-0.9))
    self.assertTrue(kept(vLead=2.9, vLat=0.0))
    self.assertTrue(kept(vLead=8.0, vLat=-1.1))


class TestSignEdges(unittest.TestCase):
  def test_empty_and_odd_text(self):
    for text in ("", "   ", "\n", "٪؟", "---", "0", "7", "999", "120120"):
      with self.subTest(text):
        self.assertIsNone(parse_bilingual_speed_text(text))
    self.assertEqual(read_sign_text(None).kind, SignKind.UNKNOWN)

  def test_all_posted_limits_in_both_scripts(self):
    arabic = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
    self.assertIsNone(parse_bilingual_speed_text("150"))  # no UAE road posts it, so it is a misread
    for kph in (*range(20, 141, 10), 160):
      west, east = str(kph), str(kph).translate(arabic)
      for text in (west, east, f"{west} {east}", f"{east}\n{west}", f"{west} km/h", f"{east} كم/س", f"السرعة القصوى {east} MAX {west}"):
        with self.subTest(text):
          self.assertEqual(parse_bilingual_speed_text(text), kph)

  def test_scripts_that_disagree_are_not_trusted_blindly(self):
    """A misread digit must not produce a limit that neither script shows."""
    self.assertIn(parse_bilingual_speed_text("80 / ١٢٠"), (None, 80, 120))

  def test_exit_number_in_either_language(self):
    self.assertEqual([read_sign_text(t).exit_number for t in ("EXIT 41", "مخرج ٤١")], ["41", "41"])

  def test_a_limit_equal_to_a_side_value_is_not_borrowed(self):
    self.assertIsNone(parse_bilingual_speed_text("MIN 60 60"))
    self.assertIsNone(parse_bilingual_speed_text("TRUCKS 80 80"))
    self.assertIsNone(parse_bilingual_speed_text("60 MIN 60"))
    self.assertIsNone(parse_bilingual_speed_text("80 TRUCKS 80"))

  def test_a_named_sign_keeps_its_kind_with_a_limit_on_it(self):
    school = read_sign_text("SCHOOL 30")
    self.assertEqual((school.kind, school.limit_kph), (SignKind.SCHOOL, 30.0))
    self.assertEqual(read_sign_text("120").kind, SignKind.MAX_SPEED)


class TestConventions(unittest.TestCase):
  def test_snap_keeps_values_between_posted_limits(self):
    for kph in (0.0, 25.0, 64.4, 72.4, 88.5, 104.6):
      self.assertEqual(snap_to_posted_kph(kph), kph)

  def test_every_posted_limit_survives_a_trip_through_mph(self):
    for kph in range(20, 161, 10):
      self.assertEqual(snap_to_posted_kph(round(kph / 1.609344, 1) * 1.609344), kph)

  def test_school_hours_edges(self):
    day = lambda d, h, m=0: dt.datetime(2027, 1, d, h, m, tzinfo=UAE_TZ)  # noqa: E731
    active = lambda now: active_school_limit_kph(Emirate.ABU_DHABI, now, 40.0, 40.0, 10.0) > 0.0  # noqa: E731
    self.assertTrue(active(day(4, 7, 30)))
    self.assertFalse(active(day(2, 7, 30)))  # Saturday
    self.assertFalse(active(day(3, 7, 30)))  # Sunday
    self.assertFalse(active(day(4, 3)))
    self.assertFalse(active(day(4, 21)))

  def test_school_street_limits(self):
    limit = lambda posted, kph: active_school_limit_kph(Emirate.ABU_DHABI, SCHOOL_HOURS, 40.0, posted, kph / 3.6)  # noqa: E731
    self.assertGreater(limit(60.0, 100.0), 0.0)
    self.assertEqual(limit(61.0, 40.0), 0.0)
    self.assertGreater(limit(0.0, 74.0), 0.0)
    self.assertEqual(limit(0.0, 76.0), 0.0)


class FakeSM(dict):
  def __init__(self, lat, lon, v, lead_m=None):
    services = ("carState", "modelV2", "radarState", "driverMonitoringState", "gpsLocation", "helioraObjectTracks", "helioraMultiCamState")
    msgs = {s: messaging.new_message(s) for s in services}
    super().__init__({k: getattr(m, k) for k, m in msgs.items()})
    self.alive = dict.fromkeys(msgs, True) | {"navInstruction": False}
    self.logMonoTime = dict.fromkeys(msgs, 0)
    self["carState"].vEgo, self["carState"].gearShifter = v, "drive"
    self["helioraMultiCamState"].canVisionActive, self["helioraMultiCamState"].autoLaneChangeState = True, 6
    self["gpsLocation"].latitude, self["gpsLocation"].longitude = lat, lon
    if lead_m is not None:
      lead = self["radarState"].leadOne
      lead.present, lead.dRel, lead.vLead = True, lead_m, v


class TestRuntime(unittest.TestCase):
  def runtime(self, **params):
    store = {"HelioraFSD": True, "HelioraFSDYield": True, "HelioraUAE": True} | params
    p = SimpleNamespace(get=lambda k, **_: store.get(k), put=store.__setitem__, put_bool=store.__setitem__)
    rt = FSDRuntime(p)
    rt.map_index = UAEMapIndex({"roundabouts": [{"name": "test", "lat": 25.0, "lon": 55.0, "radius_m": 30.0}]})
    return rt

  def test_lead_near_a_roundabout_is_not_traffic_from_the_left(self):
    out = self.runtime().update(FakeSM(25.0015, 55.0, 15.0, lead_m=17.0))
    self.assertNotIn("yield", out.reasons)

  def test_no_overtaking_sign_stops_overtake_offers(self):
    for context, offer in (("", "left"), ("school_zone,no_overtaking", "none")):
      sm = FakeSM(24.5, 54.5, 25.0, lead_m=60.0)
      sm["radarState"].leadOne.vLead = 18.0
      sm["modelV2"].laneLines = [{"y": [y]} for y in (-5.4, -1.8, 1.8, 5.4)]
      sm["modelV2"].laneLineProbs = [0.9] * 4
      out = self.runtime(HelioraFSDAutoLaneChange=True, HelioraUAESignContext=context).update(sm)
      self.assertEqual(out.proposed_lane_change, offer)

  def test_school_sign_from_the_fused_limit(self):
    far = (24.5, 54.5)
    for fused, control, expected in ((30, True, 30.0), (40, True, 40.0), (0, True, None), (60, True, None), (30, False, None)):
      with self.subTest((fused, control)):
        inp = self.runtime(HelioraUAEFusedLimitKph=fused, HelioraUAESchoolZoneControl=control).build_inputs(FakeSM(*far, 12.0))
        self.assertEqual(inp.school_zone_kph if inp.school_zone else None, expected)

  def test_circulating_car_reaches_the_planner(self):
    rt = self.runtime(HelioraUAERoundaboutYield=True)
    clock = [0.0]
    with unittest.mock.patch("openpilot.selfdrive.heliora.fsd_runtime.time.monotonic", lambda: clock[0]):
      for i in range(260):
        clock[0] = i * DT
        d = 80.0 - i * 0.3
        if d < 10.0:
          break
        sm = FakeSM(25.0 + (30.0 + d) / 111195.0, 55.0, 6.0)
        sm["helioraObjectTracks"].available = True
        sm["helioraObjectTracks"].tracks = [{"class": "vehicle", "dRel": d + 5.0, "yRel": 12.0, "vLead": 0.0, "vLat": -7.0, "prob": 0.9}]
        out = rt.update(sm)
    self.assertIn("roundabout", out.reasons)
    self.assertIn("yield to traffic from the left", out.advisory)
    self.assertLess(out.a_target, -1.0)

  def test_detector_offline_still_slows_but_never_yields(self):
    rt = self.runtime(HelioraUAERoundaboutYield=True)
    clock = [0.0]
    advisories = set()
    with unittest.mock.patch("openpilot.selfdrive.heliora.fsd_runtime.time.monotonic", lambda: clock[0]):
      for i in range(200):
        clock[0] = i * DT
        sm = FakeSM(25.0 + (110.0 - i * 0.4) / 111195.0, 55.0, 8.0)
        sm.alive["helioraObjectTracks"] = False
        advisories.add(rt.update(sm).advisory)
    self.assertFalse(any("yield to traffic" in a for a in advisories))
    self.assertTrue(any("give way" in a for a in advisories))

  def test_losing_gps_forgets_the_roundabout(self):
    rt = self.runtime()
    for i in range(60):
      rt.update(FakeSM(25.0 + (110.0 - i) / 111195.0, 55.0, 20.0))
    rt.update(FakeSM(0.0, 0.0, 20.0))
    self.assertEqual(rt.roundabout.phase, Phase.NONE)
    self.assertEqual(rt.last_outputs.advisory, "")

  def test_braking_is_on_even_when_the_stored_yield_flag_is_off(self):
    # The shipped libparams default for HelioraUAERoundaboutYield is "0"; the UAE left-priority rule still applies.
    for enabled in (False, True):
      rt = self.runtime() if enabled else self.runtime(HelioraUAERoundaboutYield=False)
      clock = [0.0]
      with unittest.mock.patch("openpilot.selfdrive.heliora.fsd_runtime.time.monotonic", lambda clock=clock: clock[0]):
        reasons: set[str] = set()
        for i in range(120):  # 90 m at 15 m/s
          clock[0] = i * DT
          out = rt.update(FakeSM(25.0 + (160.0 - i * 0.75) / 111195.0, 55.0, 15.0))
          reasons.update(out.reasons)
      # The mapped 25 km/h approach cap applies either way; the switch only gates the monitor's braking.
      self.assertIn("roundabout", reasons)
      self.assertIn("give way to the left", out.advisory)  # the driver is told either way


  def drive_in(self, rt, tracks=(), tracks_alive=True, gps=lambda i: True):
    clock, outs = [0.0], []
    with unittest.mock.patch("openpilot.selfdrive.heliora.fsd_runtime.time.monotonic", lambda: clock[0]):
      for i in range(200):  # from 100 m to 10 m before the edge at 9 m/s
        clock[0] = i * DT
        sm = FakeSM(25.0 + (130.0 - i * 0.45) / 111195.0, 55.0, 9.0)
        sm.alive["gpsLocation"], sm.alive["helioraObjectTracks"] = gps(i), tracks_alive
        sm["helioraObjectTracks"].available, sm["helioraObjectTracks"].tracks = True, list(tracks)
        outs.append(rt.update(sm))
    return outs

  def test_a_tracked_car_from_the_left_reaches_the_brakes(self):
    car = {"class": "vehicle", "dRel": 20.0, "yRel": 12.0, "vLead": 0.0, "vLat": -7.0, "prob": 0.9}
    out = self.drive_in(self.runtime(HelioraUAERoundaboutYield=True), [car])[-1]
    # Yields, but gently: map-based roundabout braking is floored at -1.5 m/s^2.
    self.assertLess(out.a_target, -1.0)
    self.assertGreaterEqual(out.a_target, -1.5)
    self.assertIn("yield to traffic from the left", out.advisory)
    for kw in ({"tracks": [car | {"yRel": -12.0, "vLat": 7.0}]}, {"tracks": [car], "tracks_alive": False}, {"tracks": []}):
      with self.subTest(kw):
        out = self.drive_in(self.runtime(HelioraUAERoundaboutYield=True), **kw)[-1]
        self.assertGreaterEqual(out.a_target, -1.5)
        self.assertIn("give way to the left", out.advisory)

  def test_non_route_mapped_roundabout_slows_smoothly_and_yields_to_the_left(self):
    # No navigation route at all: the roundabout is known only from the map.
    car = {"class": "vehicle", "dRel": 20.0, "yRel": 12.0, "vLead": 0.0, "vLat": -7.0, "prob": 0.9}
    for tracks in ([], [car]):
      with self.subTest(left_traffic=bool(tracks)):
        rt = self.runtime()  # HelioraUAERoundaboutYield left at its default
        clock, prev_a, max_jerk, min_a = [0.0], 0.0, 0.0, 0.0
        caps, advisories, reasons = set(), [], set()
        with unittest.mock.patch("openpilot.selfdrive.heliora.fsd_runtime.time.monotonic", lambda clock=clock: clock[0]):
          for i in range(240):  # from 190 m to past the edge at 15 m/s, 20 Hz
            clock[0] = i * DT
            sm = FakeSM(25.0 + (190.0 - i * 15.0 * DT) / 111195.0, 55.0, 15.0)
            sm["helioraObjectTracks"].available = True
            sm["helioraObjectTracks"].tracks = list(tracks)
            inp = rt.build_inputs(sm)
            self.assertIn(inp.nav_maneuver_type, ("", "none"))
            out = rt.planner.update(inp)
            a = out.a_target if math.isfinite(out.a_target) else 0.0
            if inp.roundabout and math.isfinite(out.v_cap_ms):
              caps.add(round(out.v_cap_ms * 3.6, 1))
            if i:
              max_jerk = max(max_jerk, abs(a - prev_a) / DT)
            prev_a = a
            min_a = min(min_a, a)
            advisories.append(out.advisory)
            reasons.update(out.reasons)
        self.assertIn(25.0, caps)                       # v5 approach cap
        self.assertLess(min_a, -0.3)                    # it does slow down
        self.assertGreaterEqual(min_a, -1.5)            # no hard braking
        self.assertLessEqual(max_jerk, 2.2 + 1e-6)      # jerk-limited at the comfort jerk
        self.assertIn("roundabout", reasons)
        self.assertTrue(any("left" in a for a in advisories))
        if tracks:
          self.assertTrue(any("yield to traffic from the left" in a for a in advisories))

  def test_without_a_position_there_is_no_roundabout(self):
    outs = self.drive_in(self.runtime(HelioraUAERoundaboutYield=True), gps=lambda i: i < 100)
    self.assertIn("Roundabout", outs[99].advisory)
    self.assertNotIn("Roundabout", outs[100].advisory)
    self.assertNotIn("roundabout", outs[100].reasons)

  def test_yielding_at_the_line_asks_for_a_stop(self):
    for asked in (False, True):
      out = FSDPlanner().update(FSDInputs(v_ego=0.2, roundabout_a_max=-1.0, roundabout_should_stop=asked, roundabout_advisory="Roundabout: yield"))
      self.assertEqual((out.should_stop, out.advisory), (asked, "Roundabout: yield"))

  def test_school_zone_from_the_sign_reader(self):
    for on, fused, active in ((True, 40, True), (True, 30, True), (True, 0, False), (True, 60, False), (False, 40, False)):
      with self.subTest(on=on, fused=fused):
        inp = self.runtime(HelioraUAESchoolZoneControl=on, HelioraUAEFusedLimitKph=fused).build_inputs(FakeSM(24.5, 54.5, 12.0))
        self.assertEqual(inp.school_zone, active)
        if active:
          self.assertEqual(inp.school_zone_kph, float(fused))

  def test_school_zone_from_the_map_follows_the_clock(self):
    rt = self.runtime()
    rt.map_index = UAEMapIndex({"school_zones": [{"name": "test", "lat": 25.2, "lon": 55.3, "radius_m": 200.0, "limit_kph": 40.0}]})
    for now, active in ((SCHOOL_HOURS, True), (NIGHT, False)):
      with self.subTest(now), unittest.mock.patch("openpilot.selfdrive.heliora.fsd_runtime.dt.datetime") as clock:
        clock.now.return_value = now
        self.assertEqual(rt.build_inputs(FakeSM(25.2, 55.3, 12.0)).school_zone, active)


if __name__ == "__main__":
  unittest.main()
