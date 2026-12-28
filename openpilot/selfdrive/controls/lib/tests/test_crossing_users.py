import unittest

from openpilot.cereal import custom
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.crossing_users import CrossingUsers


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

  def test_keeps_the_speed_of_a_cyclist_ahead(self):
    self.assertAlmostEqual(drive(10.0, 40.0, 0.3, 0.0, cls="cyclist", v=5.0)[-1][0].vLead, 5.0)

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
