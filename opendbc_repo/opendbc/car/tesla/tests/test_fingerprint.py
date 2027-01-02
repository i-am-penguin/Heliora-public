import time
import unittest
from collections import Counter
from unittest import mock

from opendbc.car import car_helpers
from opendbc.car.can_definitions import CanData
from opendbc.car.car_helpers import TESLA_LIKELY, TESLA_PARTY_MESSAGES, fingerprint, is_tesla
from opendbc.car.fingerprints import _FINGERPRINTS
from opendbc.car.fw_versions import FW_QUERY_CONFIGS
from opendbc.car.tesla.fingerprints import FW_VERSIONS
from opendbc.car.tesla.values import CAR
from opendbc.car.structs import CarParams

EPS = (CarParams.Ecu.eps, 0x730, None)
JUNIPER_EPS = b"TeMYG4_Main_0.0.0 (92),Y4OC003.11.2"


class FakeCar:
  """The party bus of a Tesla, with a steering computer that answers and nothing on bus 1"""
  def __init__(self, fw=JUNIPER_EPS, messages=TESLA_PARTY_MESSAGES, deaf_for=0):
    self.fw = fw
    self.messages = messages
    self.deaf_for = deaf_for  # requests that the steering computer misses, as if it had just woken up
    self.sent: Counter = Counter()
    self.obd: list[bool] = []
    self.answers: list[bytes] = []
    self.rest: list[bytes] = []

  def recv(self, wait_for_one=False):
    if wait_for_one:
      time.sleep(0.001)
    # other modules also use addresses where diagnostic answers are expected
    msgs = [CanData(a, bytes(n), 0) for a, n in self.messages.items()] + [CanData(0x7A8, b"\x23" * 8, 0)]
    msgs += [CanData(0x738, a, 0) for a in self.answers]
    self.answers = []
    return [msgs]

  def send(self, msgs):
    for m in msgs:
      self.sent[(m.src, m.address)] += 1
      if (m.src, m.address) != (0, 0x730):
        continue
      if self.deaf_for > 0:
        self.deaf_for -= 1
      elif m.dat[:3] == b"\x02\x3e\x00":  # tester present
        self.answers.append(b"\x02\x7e\x00".ljust(8, b"\0"))
      elif m.dat[:4] == b"\x03\x22\xf1\x95":  # software version
        data = b"\x62\xf1\x95" + self.fw
        self.answers.append(bytes([0x10, len(data)]) + data[:6])
        self.rest = [bytes([0x20 | (i // 7 + 1) & 0xF]) + data[6 + i:13 + i].ljust(7, b"\0") for i in range(0, len(data) - 6, 7)]
      elif m.dat[0] >> 4 == 3:  # flow control
        self.answers += self.rest
        self.rest = []

  def fingerprint(self):
    return fingerprint(self.recv, self.send, self.obd.append, None)


class TestTeslaFingerprint(unittest.TestCase):
  def test_every_known_steering_computer_on_bus_0_only(self):
    with mock.patch.object(car_helpers, "FRAME_FINGERPRINT", 1), mock.patch.object(car_helpers, "can_fingerprint", return_value=(None, {})):
      for model, ecus in FW_VERSIONS.items():
        for fw in ecus[EPS]:
          with self.subTest(fw=fw):
            car = FakeCar(fw)
            candidate, _, _, car_fw, source, _ = car.fingerprint()
            self.assertEqual((candidate, source), (model, CarParams.FingerprintSource.fw))
            self.assertEqual([f.fwVersion for f in car_fw], [fw])
            self.assertEqual(set(car.sent), {(0, 0x730)})  # nothing on bus 1, where no one would acknowledge it
            self.assertNotIn(True, car.obd)

  def test_waits_for_a_steering_computer_that_wakes_up(self):
    car = FakeCar(deaf_for=4)
    self.assertEqual(car.fingerprint()[0], CAR.TESLA_MODEL_Y)
    self.assertEqual(set(car.sent), {(0, 0x730)})

  def test_silent_steering_computer(self):
    car = FakeCar(deaf_for=10**6)
    self.assertIsNone(car.fingerprint()[0])
    self.assertEqual(set(car.sent), {(0, 0x730)})

  def test_the_scan_for_all_brands_sends_on_bus_1(self):
    # what happened before: this is the traffic that nothing on a Tesla acknowledges
    car = FakeCar()
    with mock.patch.object(car_helpers, "is_tesla", return_value=False):
      self.assertEqual(car.fingerprint()[0], CAR.TESLA_MODEL_Y)
    unanswered = sum(n for (bus, _), n in car.sent.items() if bus == 1)
    self.assertGreater(unanswered, 0)
    self.assertIn(True, car.obd)

  def test_no_scan_when_a_message_is_missing(self):
    # one message that a new version drops or changes must not bring the scan for all brands back
    for missing in TESLA_PARTY_MESSAGES:
      with self.subTest(missing=hex(missing)):
        car = FakeCar(messages={a: n for a, n in TESLA_PARTY_MESSAGES.items() if a != missing})
        with mock.patch.object(car_helpers.is_tesla, "__defaults__", (0.02, 0.05)):
          self.assertEqual(car.fingerprint()[0], CAR.TESLA_MODEL_Y)
        self.assertEqual(set(car.sent), {(0, 0x730)})

  def test_waits_for_a_car_that_wakes_up(self):
    car = FakeCar(messages=dict(list(TESLA_PARTY_MESSAGES.items())[:TESLA_LIKELY]))
    start = time.monotonic()

    def recv(wait_for_one=False):
      if time.monotonic() - start > 0.1:
        car.messages = TESLA_PARTY_MESSAGES
      return car.recv(wait_for_one)
    self.assertTrue(is_tesla(recv, timeout=0.02, wake_up_timeout=5))
    self.assertLess(time.monotonic() - start, 2)

  def test_other_cars_keep_the_normal_scan(self):
    too_few = dict(list(TESLA_PARTY_MESSAGES.items())[:TESLA_LIKELY - 1])
    wrong_lengths = dict.fromkeys(TESLA_PARTY_MESSAGES, 5)
    for messages in (too_few, wrong_lengths):
      self.assertFalse(is_tesla(FakeCar(messages=messages).recv, timeout=0.05))
    most = max(len(TESLA_PARTY_MESSAGES.items() & messages.items()) for fps in _FINGERPRINTS.values() for messages in fps)
    self.assertLess(most, TESLA_LIKELY)

  def test_tesla_needs_nothing_from_other_buses(self):
    self.assertEqual({r.bus for r in FW_QUERY_CONFIGS["tesla"].requests}, {0})
    self.assertEqual({ecu for ecus in FW_VERSIONS.values() for ecu in ecus}, {EPS})

  def test_heliora_fallback_never_scans_other_buses(self):
    cases = [
      {},
      {a: n for a, n in list(TESLA_PARTY_MESSAGES.items())[:3]},
      dict.fromkeys(TESLA_PARTY_MESSAGES, 5),
    ]
    for messages in cases:
      with self.subTest(messages=messages):
        car = FakeCar(messages=messages)
        with mock.patch.object(car_helpers, "TESLA_WAKE_UP_TIME", 0.03), \
             mock.patch.object(car_helpers.is_tesla, "__defaults__", (0.01, 0.03)):
          result = fingerprint(car.recv, car.send, car.obd.append, None, tesla_only=True)
        self.assertEqual(result[0], CAR.TESLA_MODEL_Y)
        self.assertEqual(set(car.sent), {(0, 0x730)})
        self.assertNotIn(True, car.obd)

  def test_heliora_unrecognized_car_fails_without_scanning(self):
    for car in (FakeCar(messages={}, deaf_for=10**6),
                FakeCar(messages={}, fw=b"unknown steering firmware")):
      with mock.patch.object(car_helpers, "TESLA_WAKE_UP_TIME", 0.03), \
           mock.patch.object(car_helpers.is_tesla, "__defaults__", (0.01, 0.03)):
        result = fingerprint(car.recv, car.send, car.obd.append, None, tesla_only=True)
      self.assertIsNone(result[0])
      self.assertEqual(set(car.sent), {(0, 0x730)})
      self.assertNotIn(True, car.obd)

  def test_heliora_waits_for_late_car_and_steering(self):
    car = FakeCar(messages={})
    start = time.monotonic()
    original_recv = car.recv
    original_send = car.send

    def recv(wait_for_one=False):
      if time.monotonic() - start > 0.25:
        car.messages = TESLA_PARTY_MESSAGES
        car.deaf_for = 0
      return original_recv(wait_for_one)

    car.deaf_for = 1
    with mock.patch.object(car_helpers, "TESLA_WAKE_UP_TIME", 2.0), \
         mock.patch.object(car_helpers.is_tesla, "__defaults__", (0.01, 2.0)):
      result = fingerprint(recv, original_send, car.obd.append, None, tesla_only=True)
    self.assertEqual(result[0], CAR.TESLA_MODEL_Y)
    self.assertEqual(set(car.sent), {(0, 0x730)})
    self.assertNotIn(True, car.obd)


if __name__ == "__main__":
  unittest.main()
