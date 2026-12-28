"""The car: its real lead tracking, planner, overlays and controllers, fed by a model of what the camera reports.

Real code: RadarD, LongitudinalPlanner with FSDRuntime and HelioraLongitudinalSafety, LongControl, clip_curvature,
LatControlAngle, LateralBufferController and the Tesla CarController.

Modelled: the camera. The driving model itself does not run, so it is given no credit for slowing down by itself: its
own acceleration request is always a little above the present one. The 2026 Model Y sends no radar tracks to openpilot,
so leads come from vision alone. Pedestrians are not leads for the driving model here. The car sees them only through
the object detector, which is one of the options that are off by default. The detector has no class for debris.
"""
from __future__ import annotations

import atexit
import math
import zlib
from collections import deque
from types import SimpleNamespace

import numpy as np

from opendbc.car.structs import car
from openpilot.cereal import custom, log
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.selfdrive.controls.lib.heliora_detector.tracker import wide_camera_turn
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA, RadarD
from openpilot.selfdrive.modeld.constants import ModelConstants
from tools.heliora_sim.branch_hooks import BranchStack, eval_lateral_buffer
from tools.heliora_sim.perception import RANGE_M
from tools.heliora_sim.physics import DT_MODEL, DT_SIM, EgoState, Road
from tools.heliora_sim.road_test.sight import visible
from tools.heliora_sim.road_test.world import LANE_M, Actor, Fault, Scenario

CAMERA_DELAY_S = 0.15
LEAD_T = np.asarray(ModelConstants.LEAD_T_IDXS)
PLAN_T = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0])
OPTIONS = {  # what each mode turns on; the rest is off, as shipped
  "shipped": (),
  "detector": ("HelioraObjectDetector",),
  "options": ("HelioraLongitudinalSafety", "HelioraObjectDetector", "HelioraLateralBuffer"),
}
SMALL = ("pedestrian", "animal", "debris")


class Messages(dict):
  """The parts of SubMaster that the planner and radard use."""

  def __init__(self) -> None:
    super().__init__()
    self.seen = _Default(True)
    self.alive = _Default(False)
    self.valid = _Default(True)
    self.logMonoTime = _Default(0)
    self.recv_frame = _Default(0)

  @property
  def data(self) -> Messages:
    return self

  def all_checks(self, _services=None) -> bool:
    return True


class _Default(dict):
  def __init__(self, value) -> None:
    super().__init__()
    self.value = value

  def __missing__(self, _key):
    return self.value


class Camera:
  """Leads and object tracks as the camera reports them: late, noisy, limited in range and blocked by other traffic."""

  def __init__(self, sc: Scenario) -> None:
    self.weather = sc.weather
    self.faults = sc.faults
    self.rng = np.random.default_rng(zlib.crc32(sc.name.encode()) + sc.seed)
    self.noise: dict[str, np.ndarray] = {}
    self.estimate: dict[str, list[float]] = {}
    self.late: deque[tuple[list[dict], list[dict]]] = deque()
    self.last: tuple[list[dict], list[dict]] = ([], [])

  def _fault(self, t: float, kind: str) -> Fault | None:
    return next((f for f in self.faults if f.kind == kind and f.t0 <= t < f.t0 + f.duration), None)

  def _measure(self, act: Actor, gap: float) -> dict:
    noise = self.noise.setdefault(act.name, self.rng.normal(size=3))
    keep = np.exp(-DT_MODEL / np.array([1.0, 0.5, 0.5]))
    noise[:] = keep * noise + np.sqrt(1.0 - keep ** 2) * self.rng.normal(size=3)
    est = self.estimate.setdefault(act.name, [act.v, 0.0])
    prev_v = est[0]
    est[0] += DT_MODEL / 0.3 * (act.v - est[0])
    est[1] += DT_MODEL / 0.4 * ((est[0] - prev_v) / DT_MODEL - est[1])
    return {
      "name": act.name, "kind": act.kind, "d": float(act.d + 0.08 * noise[2]), "vd": act.vd, "width": act.width, "a": est[1],
      "gap": float(max(0.2, gap * (1.0 + 0.03 * noise[0]) + 0.2 * noise[0])),
      "v": float(est[0] + (0.2 + 0.006 * gap) * noise[1]),
    }

  def update(self, t: float, actors: list[Actor], ego: EgoState) -> tuple[list[dict], list[dict]]:
    vehicles, small = [], []
    for act in actors:
      group = "pedestrian" if act.kind in SMALL else "cyclist" if act.kind == "bicycle" else "vehicle"
      if visible(act, actors, ego.s, ego.d, RANGE_M[group][self.weather]):
        (small if act.kind in SMALL else vehicles).append(self._measure(act, act.gap(ego.s)))
      else:
        self.estimate.pop(act.name, None)

    if fault := self._fault(t, "range_scale"):
      for obj in vehicles:
        obj["gap"] *= fault.value
    if fault := self._fault(t, "speed_bias"):
      for obj in vehicles:
        obj["v"] += fault.value
    if fault := self._fault(t, "lead_accel"):
      for obj in vehicles:
        obj["predicted_accel"] = fault.value
    if self._fault(t, "dropout") or (self._fault(t, "flicker") and int(t / 0.3) % 2):
      vehicles, small = [], []
    if fault := self._fault(t, "ghost"):
      vehicles.append({"name": "ghost", "kind": "car", "d": ego.d, "vd": 0.0, "width": 1.9, "a": 0.0, "gap": fault.value, "v": 0.0})

    self.late.append((vehicles, small))
    if self._fault(t, "frozen"):
      return self.last
    if len(self.late) > round(CAMERA_DELAY_S / DT_MODEL):
      self.last = self.late.popleft()
    return self.last


class Detector:
  """What detectord makes of the camera's objects.

  It runs at 10 Hz and shares its time between the road and the wide camera. Each camera keeps its own track of everything it sees, and
  repeats it in between. Distance comes from where the object meets the road, so it jumps about more than the driving model's.
  """
  ROAD_SIDE = math.tan(math.radians(20.0))  # half the width of the road camera's view
  CLASSES = {"pedestrian": "pedestrian", "bicycle": "cyclist", "animal": "animal"}
  ANIMAL_FOUND = 0.6  # YOLOX-Nano found 56% of the small and 74% of the medium sized camels in Open Images photos
  WIDE_RANGE_M = {"pedestrian": 15.0, "animal": 15.0, "cyclist": 15.0, "vehicle": 35.0}  # smaller than this in the picture is not found

  def __init__(self, seed: int) -> None:
    self.rng = np.random.default_rng(seed)
    self.ids: dict[tuple[str, str], int] = {}
    self.tracks: dict[str, list[dict]] = {"road": [], "wide": []}
    self.looked_at = {"road": 0, "wide": 0}  # frame
    self.frame = 0

  def update(self, objects: list[dict], ego_d: float, v_ego: float) -> list[dict]:
    if self.frame % 2 == 0:
      camera = "wide" if wide_camera_turn(self.frame // 2, v_ego) else "road"
      before = {t["trackId"]: t for t in self.tracks[camera]}
      self.tracks[camera] = []
      for obj in objects:
        cls = self.CLASSES.get(obj["kind"], "vehicle")
        if cls == "animal" and self.rng.random() > self.ANIMAL_FOUND:
          continue
        distance, side = obj["gap"] + RADAR_TO_CAMERA, obj["d"] - ego_d
        if abs(side) > self.ROAD_SIDE * distance if camera == "road" else distance > self.WIDE_RANGE_M[cls]:
          continue
        number = self.ids.setdefault((camera, obj["name"]), len(self.ids))
        scale = 1.0 + 0.02 * self.rng.normal()  # an error in range moves the object along its line of sight
        track = {"trackId": number, "class": cls, "prob": 0.85, "vLead": max(0.0, obj["v"]),
                 "dRel": float(distance * scale), "yRel": float(side * scale + 0.1 * self.rng.normal())}
        if number in before:
          track["vLat"] = (track["yRel"] - before[number]["yRel"]) / ((self.frame - self.looked_at[camera]) * DT_MODEL)
        self.tracks[camera].append(track)
      self.looked_at[camera] = self.frame
    self.frame += 1
    return self.tracks["road"] + self.tracks["wide"]


def _lead_prob(d: float, width: float) -> float:
  """How sure the driving model is that something is the lead. It counts until its centre is 1.6 m to the side, as in perception.py, or more if it is wide."""
  return float(np.interp(abs(d) - max(width / 2.0, 0.95), [0.45, 0.85], [0.98, 0.02]))


class Car:
  def __init__(self, stack: BranchStack, sc: Scenario, mode: str = "shipped") -> None:
    from openpilot.common.params import Params
    from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner

    self.stack, self.sc, self.options = stack, sc, OPTIONS[mode]
    params = Params()
    for key in OPTIONS["options"]:
      params.put_bool(key, key in self.options)
    v0 = sc.v_kph / 3.6
    self.v_cruise = (sc.set_kph or sc.v_kph) / 3.6
    self.planner = LongitudinalPlanner(stack.CP, init_v=v0)
    self.planner.a_cruise = 0.0
    self.radard = RadarD()
    self.camera = Camera(sc)
    self.detector = Detector(sc.seed)
    detector_on = "HelioraObjectDetector" in self.options
    self.sm = Messages()
    self.sm.alive["helioraObjectTracks"] = detector_on
    self.sm.seen["helioraObjectTracks"] = detector_on
    self.sm["controlsState"] = log.ControlsState(longControlState=car.CarControl.Actuators.LongControlState.pid)
    self.sm["selfdriveState"] = log.SelfdriveState(enabled=True, active=True, personality=log.LongitudinalPersonality.standard)
    self.sm["vehicleParameters"] = log.VehicleParameters(stiffnessFactor=1.0, steerRatio=float(stack.CP.steerRatio))

    stack.LaC.reset()
    stack.LoC = type(stack.LoC)(stack.CP)
    stack.lateral_buffer_obj.reset()
    stack.car_controller.apply_angle_last = 0.0
    stack.car_controller.frame = 0
    self.reported: set[str] = set()  # road users that the planner was told about
    self.shift = 0.0
    self.raw_curvature = self.curvature = 0.0
    self.steer_limited = False
    self.frame = 0
    self.pull = 0.0  # what the slope adds to the car's own acceleration

  def _car_state(self, ego: EgoState, left_bsm: bool, right_bsm: bool) -> car.CarState:
    CS = car.CarState(vEgo=ego.v, vEgoRaw=ego.v, aEgo=ego.a + self.pull if ego.v > 0.01 else 0.0, standstill=ego.v < 0.01, gearShifter="drive",
                      steeringAngleDeg=ego.steer_angle_deg, steeringRateDeg=ego.steer_rate_deg_s, leftBlindspot=left_bsm, rightBlindspot=right_bsm,
                      vCruise=self.v_cruise * 3.6, canValid=True)
    CS.cruiseState.enabled = True
    return CS

  def _model(self, ego: EgoState, vehicles: list[dict], road: Road) -> log.ModelDataV2:
    m = log.ModelDataV2()
    m.position.t = PLAN_T.tolist()
    m.position.x = (ego.v * PLAN_T).tolist()
    m.velocity.x = [ego.v] * len(PLAN_T)
    m.orientationRate.z = [ego.v * road.curvature_at(ego.s + ego.v * t) for t in PLAN_T]
    m.action.desiredAcceleration = ego.a + 0.5
    leads = m.init("leadsV3", 3)
    for lead, ahead in zip(leads, ModelConstants.LEAD_T_OFFSETS, strict=True):
      # where each road user will be sideways when this lead applies
      sure = [(_lead_prob(v["d"] + 0.8 * v["vd"] * min(ahead, 2.0) - ego.d, v["width"]), v) for v in vehicles]
      sure = [(p, v) for p, v in sure if p > 0.05]
      lead.probTime = ahead
      lead.t = LEAD_T.tolist()
      if not sure:
        lead.x, lead.v = [150.0] * len(LEAD_T), [ego.v] * len(LEAD_T)  # the driving model always fills these in
        lead.a = lead.y = [0.0] * len(LEAD_T)
        lead.xStd = lead.vStd = lead.yStd = lead.aStd = [1.0] * len(LEAD_T)
        continue
      likely = [pv for pv in sure if pv[0] > 0.5] or sure
      prob, obj = min(likely, key=lambda pv: pv[1]["gap"])
      if prob > 0.5:
        self.reported.add(obj["name"])
      a = obj["a"] * np.exp(-LEAD_T / 1.5)
      v = np.maximum(0.0, obj["v"] + obj["a"] * 1.5 * (1.0 - np.exp(-LEAD_T / 1.5)))
      x = obj["gap"] + np.concatenate([[0.0], np.cumsum(np.diff(LEAD_T) * (v[1:] + v[:-1]) / 2.0)])
      if (wrong := obj.get("predicted_accel")) is not None:
        a, v = np.full(len(LEAD_T), wrong), obj["v"] + wrong * LEAD_T
        x = obj["gap"] + obj["v"] * LEAD_T + 0.5 * wrong * LEAD_T ** 2
      lead.prob = prob
      lead.x, lead.v, lead.a = (x + RADAR_TO_CAMERA).tolist(), v.tolist(), a.tolist()
      lead.y = [float(ego.d - obj["d"])] * len(LEAD_T)
      lead.xStd = lead.vStd = lead.yStd = lead.aStd = [1.0] * len(LEAD_T)
    return m

  def _tracks(self, ego: EgoState, vehicles: list[dict], small: list[dict]) -> custom.HelioraObjectTracks:
    msg = custom.HelioraObjectTracks.new_message(available=True)
    found = [o for o in vehicles + small if o["kind"] != "debris"]
    self.reported.update(o["name"] for o in found)
    msg.tracks = self.detector.update(found, ego.d, ego.v)
    return msg

  def _plan(self, t: float, ego: EgoState, actors: list[Actor], road: Road, left_bsm: bool, right_bsm: bool) -> None:
    sm = self.sm
    vehicles, small = self.camera.update(t, actors, ego)
    sm["carState"] = self._car_state(ego, left_bsm, right_bsm)
    sm["modelV2"] = self._model(ego, vehicles, road)
    if "HelioraObjectDetector" in self.options:
      sm["helioraObjectTracks"] = self._tracks(ego, vehicles, small)
      # Fresh tracks: the planner drops object tracks older than 0.5 s (#16).
      sm.logMonoTime["helioraObjectTracks"] = int(t * 1e9)
    for service in ("carState", "modelV2"):
      sm.logMonoTime[service] = int(t * 1e9)
      sm.recv_frame[service] = self.frame
    self.radard.update(sm, car.RadarData())
    sm["radarState"] = self.radard.radar_state.as_reader()
    self.planner.update(sm)

    from openpilot.selfdrive.controls.lib import heliora_longitudinal_safety as safety
    safety.ESCAPE_REQUEST_D = 0.0  # planner and steering are separate processes on the car, so this request never arrives
    self.shift = eval_lateral_buffer(self.stack, sm["carState"], DT_MODEL, LANE_M) if "HelioraLateralBuffer" in self.options else 0.0

    v = max(6.0, ego.v)
    preview = max(6.0, min(28.0, 0.35 * ego.v + 4.0))
    k = 0.55 * road.curvature_at(ego.s) + 0.45 * road.curvature_at(ego.s + preview)
    self.raw_curvature = -(k + 0.95 ** 2 / v ** 2 * (self.shift - ego.d) - 2.0 * 0.95 ** 2 / v * ego.psi)

  def update(self, t: float, ego: EgoState, actors: list[Actor], road: Road, left_bsm: bool, right_bsm: bool) -> tuple[float, float]:
    """Steering angle and acceleration that reach the actuators."""
    if self.frame % round(DT_MODEL / DT_SIM) == 0:
      self._plan(t, ego, actors, road, left_bsm, right_bsm)
    self.frame += 1

    stack = self.stack
    CS = self._car_state(ego, left_bsm, right_bsm)
    limits = stack.CI.get_pid_accel_limits(stack.CP, CS.vEgo, self.v_cruise)
    accel = float(stack.LoC.update(True, CS, float(self.planner.output_a_target), bool(self.planner.output_should_stop), limits))
    lp = self.sm["vehicleParameters"]
    self.curvature, limited = stack.clip_curvature(CS.vEgo, self.curvature, self.raw_curvature, 0.0)
    _, steer_deg, _ = stack.LaC.update(True, CS, stack.VM, lp, self.steer_limited, self.curvature, limited, 0.18)

    CC = car.CarControl.new_message(enabled=True, latActive=True, longActive=True)
    CC.actuators.accel = accel
    CC.actuators.steeringAngleDeg = float(steer_deg)
    CC.actuators.curvature = float(self.curvature)
    CC.actuators.longControlState = stack.LoC.long_control_state
    out, _ = stack.car_controller.update(CC.as_reader(), SimpleNamespace(out=CS, hands_on_level=0, das_control={"DAS_controlCounter": 0}), int(t * 1e9))
    self.steer_limited = abs(steer_deg - out.steeringAngleDeg) > 2.5
    if not (math.isfinite(out.steeringAngleDeg) and math.isfinite(out.accel)):
      raise FloatingPointError(f"{self.sc.name}: actuator is not finite")
    return float(out.steeringAngleDeg), float(out.accel)


_prefix: OpenpilotPrefix | None = None


def use_private_params() -> None:
  """Give this process its own settings, so that runs neither read nor change the ones on this machine."""
  global _prefix
  if _prefix is None:
    _prefix = OpenpilotPrefix(shared_download_cache=True)
    _prefix.__enter__()
    atexit.register(_prefix.__exit__, None, None, None)
