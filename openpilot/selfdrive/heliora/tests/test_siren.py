"""A siren warns the driver and slows the car a little. Nothing else that the microphone hears may do so."""
import inspect
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.cereal import messaging
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.basedir import BASEDIR
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.heliora import sirend, vision_runtime
from openpilot.selfdrive.heliora.fsd_parity import CAP_BRAKE, GENTLE_BRAKE, FSDInputs, FSDPlanner
from openpilot.selfdrive.heliora.fsd_runtime import FSDRuntime
from openpilot.selfdrive.heliora.siren import GONE_S, LOOK_HZ, MAX_SLOW_S, SAMPLE_RATE, SAMPLES, SirenTracker, log_mel
from openpilot.selfdrive.heliora.sirend import Listener
from openpilot.selfdrive.test.driving_chain import KPH, Drive, FakeSM

SOUNDS = Path(BASEDIR) / "openpilot/selfdrive/assets/sounds"
BLOCK = 800  # samples in one message of micd


def wail(seconds: float, loudness: float = 0.05) -> np.ndarray:
  """A siren that sweeps between 600 and 1400 Hz, with the harmonics of a loudspeaker horn, over some road noise."""
  rng = np.random.default_rng(0)
  t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
  phase = 2 * np.pi * np.cumsum(1000 + 400 * np.sin(2 * np.pi * t / 4.0)) / SAMPLE_RATE
  siren = sum(np.sin(k * phase) / k for k in range(1, 6))
  return loudness * (siren / siren.std() + 0.1 * rng.normal(size=len(t)))


def road_noise(seconds: float) -> np.ndarray:
  noise = np.fft.rfft(np.random.default_rng(1).normal(size=int(seconds * SAMPLE_RATE)))
  noise /= np.maximum(60.0, np.fft.rfftfreq(int(seconds * SAMPLE_RATE), 1 / SAMPLE_RATE))
  sound = np.fft.irfft(noise)
  return 0.05 * sound / sound.std()


def chime(name: str, seconds: float) -> np.ndarray:
  with wave.open(str(SOUNDS / name)) as f:
    sound = np.frombuffer(f.readframes(f.getnframes()), np.int16) / 32768.0
    sound = np.interp(np.arange(0, len(sound), f.getframerate() / SAMPLE_RATE), np.arange(len(sound)), sound)
  return np.tile(sound, int(np.ceil(seconds * SAMPLE_RATE / len(sound))))


def listen(net, sound: np.ndarray):
  """What sirend publishes while it hears this, with the time of each message"""
  listener, out, next_look = Listener(net), [], 0.0
  data = (np.clip(sound, -1.0, 1.0) * 32767).astype(np.int16)
  for i in range(0, len(data) - BLOCK, BLOCK):
    t = 100.0 + i / SAMPLE_RATE
    listener.add(data[i:i + BLOCK].tobytes(), t)
    if t >= next_look and (msg := listener.look(t)) is not None:
      out.append((t - 100.0, msg.helioraSiren))
      next_look = t + 1.0 / LOOK_HZ - 1e-6
  return out


class AlwaysDue:
  """The model without the pacing of vision_runtime, so a test does not take as long as the sound"""
  input_name, paused_for = "patches", ""

  def __init__(self, net):
    self.run = net.session.run

  def due(self):
    return True


@pytest.fixture(scope="module")
def net():
  pytest.importorskip("onnxruntime")
  return AlwaysDue(vision_runtime.load("yamnet", LOOK_HZ))


@pytest.mark.parametrize("loudness", [0.1, 0.003])
def test_hears_a_siren(net, loudness):
  out = listen(net, wail(10.0, loudness))
  first = next(t for t, m in out if m.heard)
  assert 2.0 < first < 6.0


def test_ignores_road_noise_and_silence(net):
  assert not any(m.heard for _, m in listen(net, road_noise(10.0)))
  assert not any(m.heard for _, m in listen(net, np.zeros(SAMPLE_RATE * 5)))


@pytest.mark.parametrize("name", sorted(p.name for p in SOUNDS.glob("*.wav")))
def test_ignores_the_alerts_of_the_comma_itself(net, name):
  """They play right next to the microphone. An alert that sounds like a siren would keep itself going."""
  assert not any(m.heard for _, m in listen(net, chime(name, 8.0)))


def test_log_mel_matches_yamnet():
  """A tone ends up in the band that TensorFlow's mel scale puts it in, and silence reads ln(0.001)"""
  t = np.arange(SAMPLES) / SAMPLE_RATE
  out = log_mel(0.5 * np.sin(2 * np.pi * 1000 * t))
  assert out.shape == (1, 96, 64) and out.dtype == np.float32
  edges = np.linspace(*(1127 * np.log1p(np.array([125.0, 7500.0]) / 700)), 66)
  assert abs(out[0].mean(0).argmax() - np.abs(edges[1:-1] - 1127 * np.log1p(1000 / 700)).argmin()) <= 1
  assert np.allclose(log_mel(np.zeros(SAMPLES)), np.log(1e-3))


def test_tracker_needs_a_lasting_siren():
  def track(scores):
    tracker = SirenTracker()
    return [tracker.update(s, i / LOOK_HZ) for i, s in enumerate(scores)]
  assert not any(track([0.9] * 4 + [0.0] * 20))  # a horn of 2 s
  assert not any(track([0.9, 0.0, 0.9, 0.0] * 20))
  heard = track([0.9] * 10 + [0.0] * 30)
  assert heard[4] and heard[10 + int(GONE_S * LOOK_HZ) - 2] and not heard[-1]
  assert all(track([0.9, 0.9, 0.9, 0.9, 0.9] + [0.0, 0.0, 0.0, 0.9] * 10)[4:])  # the pauses of a siren


def test_says_why_it_hears_nothing():
  calls = SimpleNamespace(input_name="x", paused_for="", due=lambda: False)
  listener = Listener(calls)
  silent = listener.look(10.0)
  assert silent is not None and silent.helioraSiren.fallbackReason == "no sound from the microphone"
  assert listener.look(10.1) is None
  listener.add(bytes(2 * BLOCK), 11.0)
  assert listener.look(11.0) is None
  calls.paused_for = "the comma is hot"
  paused = listener.look(12.0)
  assert paused is not None and not paused.helioraSiren.available


def test_sound_stays_on_the_comma():
  """Only the score leaves sirend, the log does not get even that, and nothing here writes a file"""
  assert set(messaging.new_message("helioraSiren").helioraSiren.schema.fields) == {"available", "fallbackReason", "heard", "score", "inferenceMs"}
  assert not SERVICE_LIST["helioraSiren"].should_log
  source = inspect.getsource(sirend)
  assert source.count("PubMaster(") == 1 and 'PubMaster(["helioraSiren"])' in source
  assert not any(word in source for word in ("open(", "write", "save", "dump", "Params"))


def drive(v_kph, heard, seconds, **car_state):
  """Through the planner, as in the car. heard: t -> bool, or None when sirend says nothing"""
  d = Drive(v_kph)
  build = FSDRuntime.build_inputs

  def build_inputs(runtime, sm):
    if (now := heard(d.t)) is not None:
      sm.set("helioraSiren", sirend.make_message(now).helioraSiren, sm.logMonoTime["carState"])
    return build(runtime, sm)

  d.planner.fsd.build_inputs = lambda sm: build_inputs(d.planner.fsd, sm)
  state = car_state.pop("state", lambda t: {})
  return d.run(seconds, each=lambda i: state(d.t))


@pytest.mark.parametrize("v_kph", [45, 80, 120])
def test_slows_down_gently_and_picks_up_again(v_kph):
  d = drive(v_kph, lambda t: 2.0 < t < 20.0, 60.0)
  assert min(d.speeds) / KPH == pytest.approx(max(30, v_kph - 20), abs=2.5)
  assert d.hardest >= -GENTLE_BRAKE - 0.01
  assert max(abs(np.diff(d.accels[5:]))) / DT_MDL < 2.5
  assert d.speeds[-1] / KPH > v_kph - 5


def test_eases_off_first_when_speeding_up():
  d = Drive(70, 120)
  d.planner.fsd._siren_heard = lambda sm: d.t >= 4.0
  d.run(16.0)
  assert max(d.accels) > 1.5 and d.hardest >= -GENTLE_BRAKE - 0.01
  assert min(np.diff(d.accels)) / DT_MDL > -2.5


def test_a_merge_still_gets_its_own_braking():
  """Only the siren's own slowdown is that gentle"""
  def brakes(siren):
    planner = FSDPlanner()
    return [planner.update(FSDInputs(v_ego=25.0, siren=siren, merge=True, posted_limit_kph=70.0)).a_target for _ in range(60)][-1]
  assert brakes(True) == pytest.approx(brakes(False)) == pytest.approx(-CAP_BRAKE)


def test_never_stops_for_a_siren():
  d = drive(25, lambda t: t > 1.0, 20.0)
  assert min(d.speeds) / KPH > 23


def test_a_siren_that_never_ends_does_not_hold_the_car_back():
  d = drive(100, lambda t: t > 1.0, MAX_SLOW_S + 40.0)
  assert d.speeds[-1] / KPH > 95


def test_the_accelerator_ends_the_slowdown():
  d = drive(100, lambda t: t > 1.0, 40.0, state=lambda t: {"gasPressed": 8.0 < t < 8.5})
  assert d.speeds[-1] / KPH > 95


def test_no_siren_changes_nothing():
  quiet, off = drive(90, lambda t: False, 10.0), drive(90, lambda t: None, 10.0)
  assert quiet.accels == off.accels and min(quiet.speeds) / KPH > 88


def test_old_reports_do_not_count():
  sm = FakeSM()
  sm.set("carState", sm["carState"], int(100e9))
  message = sirend.make_message(True).helioraSiren
  sm.set("helioraSiren", message, int(99e9))
  assert FSDRuntime._siren_heard(sm)
  sm.set("helioraSiren", message, int(90e9))
  assert not FSDRuntime._siren_heard(sm)
