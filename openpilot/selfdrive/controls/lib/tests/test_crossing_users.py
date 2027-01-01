import unittest

import numpy as np

from openpilot.cereal import custom
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.crossing_users import CrossingUsers
from openpilot.selfdrive.controls.lib.heliora_detector.tracker import wide_camera_turn


def tracks(d, y, cls="pedestrian", v=0.0, prob=0.85, occluded=False):
  msg = custom.HelioraObjectTracks.new_message(available=True)
  msg.tracks = [{"trackId": 7, "class": cls, "dRel": d, "yRel": y, "vLead": v, "prob": prob, "occluded": occluded}]
  return msg


def drive(v_ego, d, y, vy, seconds=1.0, **kw):
  users, v_user, out = CrossingUsers(), kw.get("v", 0.0), []
  for _ in range(int(seconds / DT_MDL)):
    d += (v_user - v_ego) * DT_MDL
    y += vy * DT_MDL
    out.append(users.update(tracks(d, y, **kw), v_ego, (), ()))
  return out


def measured_drive(v_ego, d, y, vy, seed, seconds=3.0, cls="pedestrian", v=0.0):
  """With errors as measured on the road: large, but most of them stay the same from look to look."""
  users, rng, out, msg = CrossingUsers(), np.random.default_rng(seed), [], None
  always, slow = rng.normal(size=2), rng.normal(size=2)
  for i in range(int(seconds / DT_MDL)):
    d += (v - v_ego) * DT_MDL
    y += vy * DT_MDL
    if i % 4 == 0 and d > 1.0:
      slow = 0.7 * slow + 0.71 * rng.normal(size=2)
      error = 0.77 * always + 0.57 * slow + 0.28 * rng.normal(size=2)
      d_std, y_std = 0.09 * d, 0.45 if d < 30.0 else 0.9
      msg = tracks(float(d + d_std * error[0]), float(y + y_std * error[1]), cls=cls, v=rng.uniform(0.0, 30.0))
      msg.tracks[0].dRelStd, msg.tracks[0].yRelStd = d_std, y_std
    out.append((users.update(msg, v_ego, (), ()), users.maybe, users.users))
  return out


def noisy_drive(v_ego, d, y, vy, seed, seconds=3.0, noise=1.0, users=None):
  """With the noise of a real detector, and new positions only when the road camera had its turn."""
  users, rng, out, msg = users or CrossingUsers(), np.random.default_rng(seed), [], None
  for i in range(int(seconds / DT_MDL)):
    d -= v_ego * DT_MDL
    y += vy * DT_MDL
    if i % 2 == 0 and not wide_camera_turn(i // 2, v_ego) and d > 1.0:
      scale = 1.0 + 0.02 * noise * rng.normal()
      msg = tracks(d * scale, y * scale + 0.1 * noise * rng.normal())
    out.append((users.update(msg, v_ego, (), ()), users.maybe))
  return out


class TestCrossingUsers(unittest.TestCase):
  def test_sees_somebody_who_will_step_into_our_path(self):
    for y, vy in ((-4.5, 1.4), (4.5, -1.4)):
      with self.subTest(y=y):
        out = drive(14.0, 45.0, y, vy)
        self.assertTrue(out[-1])
        self.assertLess(next(i for i, o in enumerate(out) if o) * DT_MDL, 0.8)
        self.assertGreater(abs(y + vy), 3.0)  # still beside the road

  def test_ignores_who_waits_walks_away_or_is_through_in_time(self):
    for name, y, vy in (("waits", -3.0, 0.0), ("walks away", -3.0, -1.4), ("through in time", 0.5, 2.5)):
      with self.subTest(name):
        self.assertFalse(any(drive(14.0, 60.0, y, vy)[10:]))

  def test_leaves_a_cyclist_ahead_to_the_driving_model(self):
    self.assertFalse(any(drive(10.0, 40.0, 0.3, 0.0, cls="cyclist", v=5.0)))
    self.assertTrue(drive(10.0, 40.0, -9.0, 3.0, cls="cyclist")[-1])

  def test_noise_does_not_make_somebody_at_the_kerb_walk(self):
    sure, maybe = 0, 0
    for seed in range(200):
      for y in (-2.8, 3.5):
        out = noisy_drive(14.0, 52.0, y, 0.0, seed)
        sure += any(s for s, _ in out)
        maybe += any(m for _, m in out)
    self.assertLess(sure, 8)  # of 400
    self.assertGreater(maybe, sure)

  def test_noise_does_not_hide_somebody_who_steps_out(self):
    late = 0
    for seed in range(100):
      out = noisy_drive(14.0, 45.0, -4.5, 1.4, seed)
      late += not any(s for s, _ in out[:int(1.0 / DT_MDL)])
    self.assertLess(late, 15)

  def test_measured_errors_rarely_put_somebody_at_the_kerb_in_our_way(self):
    sure = sum(any(s for s, _, _ in measured_drive(11.0, 45.0, -3.0, 0.0, seed)) for seed in range(200))
    self.assertLess(sure, 30)

  def test_measured_errors_do_not_hide_somebody_in_our_way(self):
    noticed = sum(any(s or m for s, m, _ in measured_drive(11.0, 45.0, y, vy, seed)[:20]) for seed in range(100) for y, vy in ((0.0, 0.0), (-4.0, 1.4)))
    self.assertGreater(noticed, 185)

  def test_two_looks_at_somebody_beside_the_road_change_nothing(self):
    for seed in range(20):
      out = measured_drive(25.0, 50.0, -4.5, 0.0, seed, seconds=8 * DT_MDL)
      self.assertFalse(any(s or m or u for s, m, u in out))

  def test_brakes_harder_the_surer_it_is(self):
    hardest = [h for seed in range(50) for _, maybe, _ in measured_drive(11.0, 45.0, -3.0, 1.4, seed) for _, h in maybe]
    self.assertGreaterEqual(min(hardest), 0.5)
    self.assertLessEqual(max(hardest), 3.0)
    self.assertGreater(max(hardest), 2.5)

  def test_brakes_sooner_for_somebody_who_first_appears_close(self):
    def hardest(d, look_from):
      users = CrossingUsers()
      for _ in range(200):
        d -= 8.3 * DT_MDL
        if d < look_from:
          msg = tracks(d, -2.6)
          msg.tracks[0].dRelStd, msg.tracks[0].yRelStd = 0.05 * d, 0.4
          if d < 11.0:
            return 9.0 if users.update(msg, 8.3, (), ()) else max([0.0, *(h for _, h in users.maybe)])
          users.update(msg, 8.3, (), ())
      return 0.0
    self.assertGreater(hardest(60.0, 15.0), hardest(60.0, 45.0) + 0.3)  # from between parked cars, or waiting in plain sight

  def test_noisy_speeds_do_not_make_a_car_ahead_look_slow(self):
    slow = [u.vLead for seed in range(50) for *_, users in measured_drive(20.0, 40.0, 0.0, 0.0, seed, cls="vehicle", v=20.0) for u in users]
    self.assertTrue(slow)
    self.assertGreater(np.mean(np.array(slow) > 15.0), 0.95)

  def test_learns_how_noisy_the_detector_is(self):
    fooled = {}
    for learns in (False, True):
      users, fooled[learns] = CrossingUsers(), 0
      for seed in range(200):
        users.reset()  # keeps what it learned
        if not learns:
          users = CrossingUsers()
        fooled[learns] += any(s for s, _ in noisy_drive(14.0, 52.0, -3.2, 0.0, seed, noise=3.0, users=users))
    self.assertGreater(fooled[False], 50)
    self.assertLess(fooled[True], fooled[False] / 2)

  def test_brakes_for_animals(self):
    self.assertTrue(drive(20.0, 60.0, -2.0, 0.0, cls="animal")[-1])  # its head may be in our way
    self.assertTrue(drive(20.0, 60.0, -7.0, 1.4, cls="animal", seconds=2.0)[-1])
    self.assertFalse(any(drive(20.0, 60.0, -4.0, 0.0, cls="animal")))

  def test_one_look_is_not_enough(self):
    users = CrossingUsers()
    self.assertFalse(any(users.update(tracks(30.0, 0.0), 10.0, (), ()) for _ in range(10)))  # the detector repeats it
    self.assertTrue(users.update(tracks(25.0, 0.0), 10.0, (), ()))

  def _views(self, people, v_ego=14.0, seconds=1.2):
    """Two views in turn, every one with its own tracks."""
    users, sent, out = CrossingUsers(), {}, []
    for i in range(int(seconds / DT_MDL)):
      t = i * DT_MDL
      if i % 3 == 0:
        view = (i // 3) % 2
        for n, (d, y, vy) in enumerate(people):
          sent[10 * view + n] = {"trackId": 10 * view + n, "class": "pedestrian", "dRel": d - v_ego * t, "yRel": y + vy * t, "prob": 0.85,
                                 "dRelStd": 2.0, "yRelStd": 0.4}
      msg = custom.HelioraObjectTracks.new_message(available=True)
      msg.tracks = list(sent.values())
      out.append(users.update(msg, v_ego, (), ()))
    return users, out

  def test_two_views_of_one_person_count_together(self):
    users, out = self._views([(45.0, 4.5, -1.4)])
    self.assertEqual(len(users.seen), 1)
    self.assertGreaterEqual(len(next(iter(users.seen.values())).looks), 7)
    self.assertTrue(out[-1])

  def test_two_people_stay_two(self):
    users, out = self._views([(45.0, 4.5, 0.0), (45.0, 7.0, 0.0)])
    self.assertEqual(len(users.seen), 2)
    self.assertFalse(any(out))

  def test_forgets_who_is_no_longer_seen(self):
    users = CrossingUsers()
    for d in (30.0, 29.5):
      out = users.update(tracks(d, 0.0), 10.0, (), ())
    self.assertTrue(out)
    self.assertFalse([users.update(tracks(29.5, 0.0), 10.0, (), ()) for _ in range(15)][-1])

  def test_the_road_camera_gets_more_looks_at_speed(self):
    self.assertEqual([wide_camera_turn(i, 5.0) for i in range(4)], [False, True, False, True])
    self.assertEqual([wide_camera_turn(i, 15.0) for i in range(4)], [False, False, False, True])

  def test_crossing_car_but_not_a_lane_change_or_a_car_ahead(self):
    self.assertTrue(drive(14.0, 45.0, -20.0, 8.0, cls="vehicle")[-1])
    self.assertFalse(any(drive(14.0, 45.0, -3.6, 1.2, cls="vehicle")))
    self.assertFalse(any(drive(14.0, 45.0, 0.0, 0.0, cls="vehicle")))

  def test_follows_our_path_in_a_bend(self):
    # The road bends right with a radius of 180 m, and somebody stands on it or 4 m beside it.
    xs = [2.0 * i for i in range(31)]
    ys = [x ** 2 / 360.0 for x in xs]
    for beside, in_way in ((0.0, True), (4.0, False)):
      with self.subTest(beside=beside):
        users = CrossingUsers()
        out = [users.update(tracks(d, beside - d ** 2 / 360.0), 10.0, xs, ys) for d in [40.0 - 0.5 * i for i in range(20)]]
        self.assertEqual(bool(out[-1]), in_way)

  def test_unsure_hidden_or_missing_tracks(self):
    self.assertFalse(any(drive(14.0, 45.0, 0.0, 0.0, prob=0.4)))
    self.assertFalse(any(drive(14.0, 45.0, 0.0, 0.0, occluded=True)))
    self.assertEqual(CrossingUsers().update(None, 14.0, [], []), [])


if __name__ == "__main__":
  unittest.main()
