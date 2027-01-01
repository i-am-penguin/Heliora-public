import json
import math
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.heliora_detector.detectord import _publish
from openpilot.selfdrive.controls.plannerd import new_signs
from openpilot.selfdrive.heliora.stop_signs import MAP_PATH, SeenSign, StopSignMap, StopSignPlanner, is_give_way, locate_signs, sign_face
from openpilot.selfdrive.test.driving_chain import KPH, Drive

SIGN_M = 90.0


def signs(at=SIGN_M, right=3.0, reach=45.0, prob=0.7, aspect=0.95, scale=1.0, miss=0.2, seed=0):
  """What the detector reports of one real sign, with noise and missed looks."""
  rng = np.random.default_rng(seed)

  def see(s):
    ahead = at - s
    if not 5.0 < ahead < reach or rng.random() < miss:
      return []
    noise = rng.normal(1.0, 0.05)
    return [SeenSign(ahead * noise / scale, right * noise / scale, aspect, prob)]
  return see


def lookalike(**face):
  see = signs()
  return lambda s: [replace(sign, **face) for sign in see(s)]


def kind(name, see):
  return lambda s: [replace(sign, kind=name) for sign in see(s)]


def drive(see, kph=40, seconds=20.0, each=None, enabled=True):
  car = Drive(kph)
  car.planner.stop_signs_enabled = enabled
  car.planner.update_uae_params = lambda: None

  def one(i):
    car.planner.seen_signs = see(car.x) if see is not None and i % 8 in (0, 2, 4) else None  # 10 Hz, but every fourth look goes to the wide camera
    return each(car) if each is not None else None
  return car.run(seconds, each=one, model_accel=1.0)


class TestStopSigns(unittest.TestCase):
  def test_stops_before_the_sign_and_stays(self):
    for kph in (20, 30, 40, 50):
      for scale in (0.8, 1.0, 1.2):  # 60, 75 and 90 cm wide
        if kph == 50 and scale < 1.0:
          continue  # seen too late, see test_too_late_to_stop
        with self.subTest(kph=kph, scale=scale):
          car = drive(signs(scale=scale, reach=45.0 * scale), kph)
          self.assertEqual(car.v, 0.0)
          self.assertTrue(car.planner.output_should_stop)
          self.assertLess(car.x, SIGN_M - (0.0 if kph == 50 else 1.5))
          self.assertGreater(car.x, SIGN_M - 11.0)
          self.assertGreaterEqual(car.hardest, -3.5)

  def test_the_accelerator_releases_the_car_and_the_sign_is_done(self):
    car = drive(signs(), seconds=40.0, each=lambda c: {"gasPressed": 18.0 < c.t < 18.5})
    self.assertGreater(car.x, SIGN_M + 60.0)
    self.assertGreater(car.v, 30 * KPH)

  def test_the_accelerator_overrides_while_braking(self):
    car = drive(signs(), each=lambda c: {"gasPressed": c.x > 65.0 and c.x < 70.0})
    self.assertGreater(min(car.speeds), 15 * KPH)
    self.assertGreater(car.x, SIGN_M)

  def test_signs_that_are_not_ours(self):
    cases = {
      "across the junction": signs(right=-9.0),
      "a side road on the right": signs(right=9.0),
      "seen from the side": signs(aspect=0.5),
      "unsure": signs(prob=0.3),
      "moves with the car": lambda s: [SeenSign(20.0, 3.0, 0.95, 0.8)],
      "a roadworks diamond": lookalike(corners=0.7),
      "a speed limit": lookalike(red=0.0),
      "one look": lambda s: [SeenSign(30.0, 3.0, 0.95, 0.9)] if s < 1.0 else [],
    }
    for name, see in cases.items():
      with self.subTest(name):
        self.assertGreater(min(drive(see).speeds), 38 * KPH)

  def test_flicker_does_not_brake(self):
    # 5 % of all looks. On recorded drives it was 16 in 60 000
    rng = np.random.default_rng(3)
    car = drive(lambda s: [SeenSign(rng.uniform(8, 45), rng.uniform(-6, 6), 0.95, 0.6)] if rng.random() < 0.05 else [], seconds=40.0)
    self.assertGreater(min(car.speeds), 38 * KPH)

  def test_a_fast_road_has_no_stop_signs(self):
    self.assertGreater(min(drive(signs(at=200.0, reach=60.0), 110).speeds), 108 * KPH)

  def test_too_late_to_stop(self):
    car = drive(signs(reach=14.0), 50)
    self.assertGreaterEqual(car.hardest, -3.5)
    self.assertGreater(car.x, SIGN_M + 50.0)

  def test_off_means_off(self):
    self.assertGreater(min(drive(signs(), enabled=False).speeds), 38 * KPH)
    self.assertGreater(min(drive(None).speeds), 38 * KPH)

  def test_braking_is_smooth(self):
    car = drive(signs(), 50)
    moving = np.array(car.accels)[np.array(car.speeds[:-1]) > 1.0]
    self.assertLess(np.abs(np.diff(moving)).max() / DT_MDL, 5.1)

  def test_a_working_traffic_light_overrules_the_sign(self):
    planner = StopSignPlanner(DT_MDL)
    see, s = signs(), 0.0
    for i in range(round(9.0 / DT_MDL)):
      accel, hold = planner.update(40 * KPH, 0.0, see(s) if i % 5 == 0 else None, light_m=max(0.0, SIGN_M - s))
      self.assertFalse(hold)
      self.assertGreaterEqual(accel, 0.0)
      s += 40 * KPH * DT_MDL

  def test_a_stop_by_the_driver_counts(self):
    planner = StopSignPlanner(DT_MDL)
    see, s, v = signs(), 0.0, 40 * KPH
    while v > 0.0:
      planner.update(v, 0.0, see(s), engaged=False)
      v = min(v, math.sqrt(max(0.0, 3.0 * (SIGN_M - 4.0 - s))))
      v = 0.0 if v < 0.4 else v
      s += v * DT_MDL
    planner.update(0.0, 0.0, None, engaged=False)
    self.assertEqual(planner.update(0.0, 0.0, None, engaged=True), (math.inf, False))

  def test_the_map_only_slows_the_car(self):
    planner = StopSignPlanner(DT_MDL)
    s, v, a, slowest = 0.0, 50 * KPH, 0.0, 99.0
    planner.tracker.set_mapped(100.0)
    while s < 200.0:
      limit, hold = planner.update(v, a, [])
      self.assertFalse(hold)
      a = min(limit, float(np.clip(50 * KPH - v, -0.5, 1.0)))
      v += a * DT_MDL
      s += v * DT_MDL
      slowest = min(slowest, v)
      self.assertGreater(a, -1.3)
    self.assertGreater(slowest, 20 * KPH)
    self.assertLess(slowest, 32 * KPH)
    self.assertGreater(v, 45 * KPH)

  def test_the_map_makes_an_unsure_sign_enough(self):
    outcomes = []
    for mapped in (None, SIGN_M + 10.0):  # maps and GPS are some meters off
      planner = StopSignPlanner(DT_MDL)
      planner.tracker.set_mapped(mapped)
      see, s = signs(prob=0.3), 0.0
      while s < SIGN_M - 10.0:
        planner.update(30 * KPH, 0.0, see(s))
        s += 30 * KPH * DT_MDL
      outcomes.append(planner.tracker.nearest() is not None)
    self.assertEqual(outcomes, [False, True])

  def test_a_give_way_sign_slows_the_car(self):
    for kph in (30, 50):
      with self.subTest(kph=kph):
        car = drive(kind("giveWay", signs(prob=0.1)), kph, seconds=30.0)
        self.assertLess(min(car.speeds), 30 * KPH)
        self.assertGreater(min(car.speeds), 20 * KPH)
        self.assertGreater(car.x, SIGN_M + 50.0)
        self.assertGreaterEqual(car.hardest, -2.5)

  def test_stops_at_a_give_way_sign_for_somebody(self):
    for coming in (False, True):
      with self.subTest(coming=coming):
        planner, see = StopSignPlanner(DT_MDL), kind("giveWay", signs(miss=0.0))
        s, v, a, hold = 0.0, 30 * KPH, 0.0, False
        for i in range(round(20.0 / DT_MDL)):
          limit, hold = planner.update(v, a, see(s) if i % 5 == 0 else None, coming=coming and i < 300)
          a = min(limit, float(np.clip(30 * KPH - v, -0.5, 1.0)))
          v = max(0.0, v + a * DT_MDL)
          s += v * DT_MDL
        self.assertEqual(hold, coming)  # also after they are gone, because the camera can't see that the way is clear
        if coming:
          self.assertTrue(SIGN_M - 9.0 < s < SIGN_M - 1.0)

  def test_give_way_signs_that_are_not_ours(self):
    for name, see in {"side road": signs(right=10.0), "two looks": lambda s: signs(miss=0.0)(s) if 60.0 < s < 62.0 else []}.items():
      with self.subTest(name):
        self.assertGreater(min(drive(kind("giveWay", see)).speeds), 38 * KPH)

  def test_a_mapped_give_way_sign_slows_the_car(self):
    planner = StopSignPlanner(DT_MDL)
    planner.tracker.set_mapped(40.0, "giveWay")
    limits = [planner.update(50 * KPH, 0.0, []) for _ in range(20)]
    self.assertLess(limits[-1][0], -0.5)
    self.assertFalse(limits[-1][1])
    self.assertEqual(planner.advisory, "Give way")

  def test_stops_behind_a_school_bus(self):
    for right in (-6.0, -2.5, 0.0, 3.0):  # coming the other way, ahead of us, in the next lane
      with self.subTest(right=right):
        car = drive(kind("stopArm", signs(right=right)), 40, seconds=40.0)
        self.assertEqual(car.v, 0.0)
        self.assertLess(car.x, SIGN_M - 9.0)
        self.assertGreater(car.x, SIGN_M - 22.0)

  def test_a_folded_stop_arm_means_nothing(self):
    self.assertGreater(min(drive(kind("stopArm", signs(right=-2.5, aspect=0.4))).speeds), 38 * KPH)

  def test_a_green_light_does_not_overrule_a_school_bus(self):
    planner = StopSignPlanner(DT_MDL)
    see, s = kind("stopArm", signs()), 0.0
    while s < SIGN_M - 20.0:
      accel, _ = planner.update(40 * KPH, 0.0, see(s), light_m=SIGN_M - 14.0 - s)
      s += 40 * KPH * DT_MDL
    self.assertLess(accel, -1.0)
    self.assertEqual(planner.advisory, "School bus")

  def test_kinds_of_signs(self):
    camera = SimpleNamespace(config=SimpleNamespace(focal_length=1000.0), direction=lambda x, y: (1.0, 0.0))
    cut = SimpleNamespace(image=np.full((256, 640, 3), (30, 160, 210), np.uint8), step=1.0, to_frame=lambda box: box)  # all yellow
    # A 3 m high bus 20 m away. Its stop arm is 22 pixels wide, and a real sign at that distance is 37
    bus = SimpleNamespace(cls="bus", prob=0.8, box=(200.0, 50.0, 320.0, 200.0))

    def see(x, size, *others, y=100.0):
      sign = SimpleNamespace(cls="stop_sign", prob=0.8, box=(x, y, x + size, y + size))
      (found,) = locate_signs(camera, cut, [sign, *others])
      return found.kind, round(found.distance)
    self.assertEqual(see(185.0, 22.5, bus), ("stopArm", 20))
    self.assertEqual(see(185.0, 22.5), ("stop", 33))
    self.assertEqual(see(185.0, 37.5, bus), ("stop", 20))
    self.assertEqual(see(450.0, 22.5, bus), ("stop", 33))
    self.assertEqual(see(185.0, 22.5, bus, y=55.0), ("stop", 33))  # a real one behind it, seen over its roof line
    cut.image[:] = 200
    self.assertEqual(see(185.0, 22.5, bus), ("stop", 33))  # a white van

  def test_is_give_way(self):
    y, x = np.mgrid[-40:41, -40:41] / 30.0
    edge = np.maximum(-y, (abs(x) * 2.0 + y) / 1.0)  # a triangle on its tip, in a box from -1 to 1
    background, white, red = (120, 130, 125), (220, 220, 220), (40, 30, 170)
    box = (10.0, 10.0, 70.0, 70.0)
    give_way = np.select([edge[..., None] < 0.6, edge[..., None] < 1.0], [white, red], background).astype(np.uint8)
    limit = np.select([np.hypot(x, y)[..., None] < 0.8, np.hypot(x, y)[..., None] < 1.0], [white, red], background).astype(np.uint8)
    self.assertTrue(is_give_way(give_way, box))
    self.assertFalse(is_give_way(give_way[::-1], box))  # a warning sign
    self.assertFalse(is_give_way(limit, box))
    self.assertFalse(is_give_way(np.full_like(limit, 120), box))

  def test_map_file(self):
    rows = json.loads(MAP_PATH.read_text())["stop_signs"]
    self.assertGreater(len(rows), 200)
    self.assertGreater(len(json.loads(MAP_PATH.read_text())["give_way_signs"]), 200)
    lat, lon, heading = rows[0]
    back = math.radians(heading + 180.0)
    before = (lat + 50.0 * math.cos(back) / 111320.0, lon + 50.0 * math.sin(back) / (111320.0 * math.cos(math.radians(lat))))
    self.assertAlmostEqual(StopSignMap().next(*before, heading) or 0.0, 50.0, delta=1.0)
    self.assertIsNone(StopSignMap().next(*before, heading + 180.0))

  def test_sign_face(self):
    y, x = np.mgrid[-40:41, -40:41] / 30.0
    octagon = np.maximum.reduce([abs(x), abs(y), (abs(x) + abs(y)) / math.sqrt(2)])
    rings = np.hypot(x, y)
    background, white, red, orange = (120, 130, 125), (220, 220, 220), (40, 30, 170), (20, 90, 220)
    pictures = {
      "stop": np.select([octagon[..., None] < 0.9, octagon[..., None] < 1.0], [red, white], background),
      "diamond": np.where((abs(x) + abs(y))[..., None] < 1.0, orange, background),
      "limit": np.select([rings[..., None] < 0.8, rings[..., None] < 1.0], [white, red], background),
    }
    faces = {name: sign_face(im.astype(np.uint8), (10.0, 10.0, 70.0, 70.0)) for name, im in pictures.items()}
    self.assertGreater(faces["stop"][0], 0.5)
    self.assertLess(faces["stop"][1], 0.5)
    self.assertGreater(faces["diamond"][1], 0.7)
    self.assertLess(faces["limit"][0], 0.1)

  def test_message_from_detector_to_planner(self):
    sent = {}
    pm = SimpleNamespace(send=lambda name, msg: sent.update({name: msg}))
    _publish(pm, True, "", 1.0, [], 120.0, [SeenSign(30.0, 3.0, 0.9, 0.8, 0.5, 0.25, "stopArm")])

    class SM(dict):
      updated = {"helioraObjectTracks": True}
      logMonoTime = {"modelV2": int(5.1e9), "helioraObjectTracks": int(5.0e9)}
    signs_seen, age = new_signs(SM(helioraObjectTracks=sent["helioraObjectTracks"].helioraObjectTracks))
    assert signs_seen is not None
    (sign,) = signs_seen
    self.assertAlmostEqual(sign.distance, 30.0)
    self.assertEqual((sign.right, sign.red, sign.corners, sign.kind), (3.0, 0.5, 0.25, "stopArm"))
    self.assertAlmostEqual(age, 0.22, places=3)


if __name__ == "__main__":
  unittest.main()
