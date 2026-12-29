"""Runs the planner and controls the car uses on made-up sensor messages, so tests can check the resulting commands."""
import math
import time

from opendbc.car import gen_empty_fingerprint
from opendbc.car.structs import car
from opendbc.car.tesla.interface import CarInterface
from opendbc.car.tesla.values import CAR
import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.drive_helpers import should_stop
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.modeld.constants import ModelConstants

KPH = 1 / 3.6
LIGHTD_STEPS = 4  # lightd writes at 5 Hz, the planner runs at 20 Hz


class DefaultMessages(dict):
  """Every known service, with its default message until a test sets one."""

  def __missing__(self, service):
    is_list = service in ("onroadEvents", "pandaStates")
    self[service] = getattr(messaging.new_message(service, 0 if is_list else None), service)
    return self[service]

  def __contains__(self, service):
    return service in SERVICE_LIST


class FakeSM(messaging.SubMaster):
  """A SubMaster without sockets. Services stay dead until a test sets them."""

  def __init__(self, **messages):
    self.data = DefaultMessages()
    self.seen = dict.fromkeys(SERVICE_LIST, False)
    self.alive, self.valid, self.updated = dict(self.seen), dict(self.seen), dict(self.seen)
    self.logMonoTime = dict.fromkeys(SERVICE_LIST, 0)
    self.recv_frame = dict.fromkeys(SERVICE_LIST, 0)
    self.frame = 0
    for service, message in messages.items():
      self.set(service, message)

  def set(self, service, message, mono_time=0):
    self.data[service] = message
    self.logMonoTime[service] = mono_time
    self.seen[service] = self.alive[service] = self.valid[service] = self.updated[service] = True

  def update(self, timeout=100):
    self.frame += 1

  def all_checks(self, service_list=None):
    return all(self.valid[s] for s in service_list or [])

  all_alive = all_valid = all_freq_ok = all_checks


def car_params():
  # As in the car: openpilot brakes, which Tesla support calls alpha longitudinal
  return CarInterface.get_params(CAR.TESLA_MODEL_Y, gen_empty_fingerprint(), [], alpha_long=True, is_release=False, docs=False)


def set_params(**values):
  params = Params()
  for key, value in values.items():
    if isinstance(value, bool):
      params.put_bool(key, value, block=True)
    else:
      params.put(key, value, block=True)


def wait_for_param(key, expected, timeout=2.0):
  """Daemons write params in the background."""
  end = time.monotonic() + timeout
  while (value := Params().get(key, return_default=True)) != expected and time.monotonic() < end:
    time.sleep(0.01)
  return value


def write_camera(light, stop_sign=False):
  """What one cycle of lightd leaves behind. The confidence comes last."""
  set_params(HelioraVisionTrafficLight=int(light), HelioraVisionStopSign=stop_sign, HelioraVisionLightConf=0.9)


def pedestrian(d_rel, y_rel=0.0):
  tracks = messaging.new_message("helioraObjectTracks").helioraObjectTracks
  tracks.available = True
  track = tracks.init("tracks", 1)[0]
  setattr(track, "class", "pedestrian")
  track.dRel, track.yRel, track.vLead, track.prob = d_rel, y_rel, 0.0, 0.9
  return tracks


class Drive:
  """Closes the loop around LongitudinalPlanner. The car follows the command exactly, like the maneuver tests."""

  def __init__(self, v_kph, cruise_kph=None):
    self.t, self.x, self.v, self.a = 0.0, 0.0, v_kph * KPH, 0.0
    self.cruise_kph = cruise_kph or v_kph
    self.planner = LongitudinalPlanner(car_params(), init_v=self.v)
    self.engaged = True
    self.accels: list[float] = []
    self.speeds = [self.v]

  def step(self, model_accel=None, model_stop_m=None, nav=None, unresponsive=False, tracks=None, model_go=None, cc_enabled=None, tracks_age=0.0, **car_state):
    now = int((self.t + 100.0) * 1e9)
    model = log.ModelDataV2()
    model.action.desiredAcceleration = self.a + 0.5 if model_accel is None else model_accel
    times = ModelConstants.T_IDXS
    if model_stop_m is not None:
      decel = self.v ** 2 / (2 * max(model_stop_m, 0.1))
      speeds = [max(0.0, self.v - decel * t) for t in times]
      model.position.x = [(self.v ** 2 - v ** 2) / (2 * max(decel, 1e-3)) for v in speeds]
      model.action.desiredAcceleration = 0.0
    else:
      speeds = [self.v] * len(times)
      model.position.x = [self.v * t for t in times]
    if model_go is not None:
      model.position.x = [4.0 * t if model_go else 0.0 for t in times]
    model.position.t = times
    model.velocity.x = speeds
    model.orientationRate.z = [0.0] * len(times)
    for m in model.init("leadsV3", 3):
      m.t = ModelConstants.LEAD_T_IDXS
      m.x, m.v, m.a = [200.0] * 6, [self.v] * 6, [0.0] * 6

    model.action.shouldStop = should_stop(self.v, model.action.desiredAcceleration)  # as modeld does

    sm = FakeSM()
    sm.set("modelV2", model, now)
    sm.set("carState", car.CarState(**({"vEgo": self.v, "aEgo": self.a, "standstill": self.v < 0.01, "vCruise": float(self.cruise_kph),
                                        "gearShifter": "drive"} | car_state)), now)
    sm.set("radarState", log.RadarState(), now)
    long_state = LongCtrlState.pid if self.engaged else LongCtrlState.off
    sm.set("controlsState", log.ControlsState(longControlState=long_state), now)
    sm.set("selfdriveState", log.SelfdriveState(enabled=self.engaged, active=self.engaged, personality="standard"), now)
    sm.set("carControl", car.CarControl(enabled=self.engaged if cc_enabled is None else cc_enabled), now)
    sm.set("vehicleParameters", log.VehicleParameters(), now)
    sm.set("driverMonitoringState", log.DriverMonitoringState(noResponseForceDecel=unresponsive), now)
    if nav is not None:
      kind, modifier, distance = nav
      sm.set("navInstruction", log.NavInstruction(maneuverType=kind, maneuverModifier=modifier, maneuverDistance=distance), now)
    if tracks is not None:
      sm.set("helioraObjectTracks", tracks, now - int(tracks_age * 1e9))
    self.planner.update(sm)

    accel = float(self.planner.output_a_target)
    self.accels.append(accel)
    if not self.engaged:
      accel = 0.0
    elif self.planner.output_should_stop:
      accel = min(-0.5, accel)
    self.v = max(0.0, self.v + accel * DT_MDL)
    self.a = accel if self.v > 0.0 else 0.0
    self.x += self.v * DT_MDL
    self.t += DT_MDL
    self.speeds.append(self.v)
    return self.accels[-1]

  def run(self, seconds, each=None, **kwargs):
    for i in range(round(seconds / DT_MDL)):
      extra = each(i) if each is not None else None
      self.step(**(kwargs | (extra or {})))
    return self

  @property
  def hardest(self):
    assert all(math.isfinite(a) for a in self.accels)
    return min(self.accels)
