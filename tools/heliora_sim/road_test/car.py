"""The car: its real lead tracking, planner, overlays and controllers, fed by a model of what the camera reports.

Real code: RadarD, LongitudinalPlanner with FSDRuntime and HelioraLongitudinalSafety, LongControl, clip_curvature,
LatControlAngle, LateralBufferController and the Tesla CarController.

Modelled: the camera. The driving model itself does not run, so it is given no credit for slowing down by itself: its
own acceleration request is always a little above the present one. The 2026 Model Y sends no radar tracks to openpilot,
so leads come from vision alone. Pedestrians are not leads for the driving model here. The car sees them only through
the object detector, which is one of the options that are off by default. Cones and debris are seen by
the detector only as well.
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
from openpilot.selfdrive.controls.lib.heliora_detector.tracker import FAST_V
from openpilot.selfdrive.controls.lib.road_obstacles import RoadObstacles, lane_middle
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA, RadarD
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.in_lane_pass import InLanePass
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
DETECTOR_RANGE_M = 100.0  # for people by day
SMALL = ("pedestrian", "animal", "debris", "cone")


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
      reach = RANGE_M[group][self.weather]
      if group == "pedestrian":
        reach *= DETECTOR_RANGE_M / RANGE_M["pedestrian"]["day"]
      if visible(act, actors, ego.s, ego.d, reach):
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


class _Seen:
  """How far the detector is off for one road user, and whether it finds them. Both mostly stay the same from one look to the next."""

  def __init__(self, rng: np.random.Generator) -> None:
    self.rng = rng
    self.always, self.slow = rng.normal(size=2), rng.normal(size=2)
    self.looked_t: float | None = None
    self.found = False

  def look(self, t: float, chance: float) -> tuple[np.ndarray, bool]:
    """Error in distance and to the side, with a spread of 1, and whether it is found."""
    past = 0.0 if self.looked_t is None else t - self.looked_t
    keep = 0.7 ** (past / 0.2)
    self.slow = keep * self.slow + math.sqrt(1.0 - keep ** 2) * self.rng.normal(size=2)
    memory = 0.0 if self.looked_t is None else 0.76 ** (past / 0.2)
    self.found = bool(self.rng.random() < chance + memory * (float(self.found) - chance))
    self.looked_t = t
    return math.sqrt(0.6) * self.always + math.sqrt(0.32) * self.slow + math.sqrt(0.08) * self.rng.normal(size=2), self.found


class Detector:
  """What detectord makes of the camera's objects, as measured on 26 PandaSet drives.

  When driving, every other look goes far ahead, and the rest take turns between nearby and the wide camera. What a look sees arrives LATE_FRAMES later.
  Each view keeps its own tracks and repeats them in between, also for a while after it stops finding something. Distance
  comes from where the object meets the road. An error in it lasts for many looks, and so does missing somebody.
  """
  FAR_M = np.array([7.5, 22.5, 37.5, 52.5, 70.0, 90.0])
  # distance error in the middle and its spread, spread to the side in m, chance to be found in one look of the far view and of the near view
  PEOPLE = np.array([[-0.03, -0.05, 0.06, 0.07, 0.05, 0.05], [0.05, 0.08, 0.09, 0.20, 0.21, 0.21],
                     [0.3, 0.37, 0.75, 1.81, 2.13, 2.13], [0.93, 0.75, 0.82, 0.59, 0.36, 0.05], [0.93, 0.64, 0.41, 0.05, 0.01, 0.0]])
  VEHICLES = np.array([[0.04, 0.04, 0.04, 0.05, -0.03, 0.05], [0.12, 0.12, 0.11, 0.18, 0.15, 0.25],
                       [0.34, 0.29, 0.44, 0.63, 0.91, 1.27], [0.98, 0.94, 0.87, 0.79, 0.62, 0.38], [0.98, 0.91, 0.72, 0.45, 0.19, 0.08]])
  # People it sees where nobody is, 71 times in 2,080 looks of the far view in the recorded drives. Most are a thing beside the
  # road that looks like somebody for a while, so they stay where they are. In our path there was none: that chance is a guess.
  FALSE_PEOPLE, FALSE_PEOPLE_AHEAD = 0.034, 0.001  # new ones per look
  FALSE_SHARES = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)
  FALSE_AHEAD_M = (16.6, 27.2, 45.8, 59.0, 73.9, 105.6, 133.1)
  FALSE_SIDE_M = (2.6, 4.3, 7.0, 8.5, 12.7, 17.0, 31.1)
  FALSE_LAST_S = (0.1, 0.1, 0.1, 0.1, 0.4, 1.4, 2.3)
  FALSE_SEEN = 0.81  # in how many of the looks meanwhile
  FALSE_JUMPS = 1.4  # from one look to the next, they move this much more than the error of real people does
  SIDE = {"far": math.tan(math.radians(15.7)), "near": math.tan(math.radians(30.5)), "wide": math.tan(math.radians(57.5))}  # half the width of each view
  CLASSES = {"pedestrian": "pedestrian", "bicycle": "cyclist", "animal": "animal", "debris": "debris"}
  # Debris, by its height in the far view, in photos of real roads. Here it is half a meter tall.
  DEBRIS_PX, DEBRIS_FOUND = [8.0, 10.0, 16.0, 24.0, 40.0, 80.0], [0.0, 0.01, 0.12, 0.41, 0.77, 0.83]
  DEBRIS_PX_M = 0.5 * 1141.5
  # Cones, by evaluate_cones.py on 42 PandaSet drives: as the tables above, with the chance in the far and in the near view.
  CONE_M = np.array([10.0, 22.5, 37.5, 52.5, 70.0])
  CONES = np.array([[0.0, 0.12, 0.16, 0.08, 0.08], [0.13, 0.10, 0.25, 0.14, 0.14], [0.3, 0.33, 0.6, 0.5, 0.6],
                    [0.6, 0.58, 0.59, 0.29, 0.0], [0.63, 0.27, 0.09, 0.02, 0.0]])
  CONE_FRAMES = 10  # 2 looks a second up to 5 s after the last cone, otherwise 1
  NEAR_CONES_FRAMES = 100
  ANIMAL_FOUND = 0.6  # a guess. In photos the detector found 54% of the animals that were 40 px tall and 79% at 80 px
  VIEW_M = {"far": 110.0, "near": 40.0, "wide": 15.0}  # further away than this is too small in the picture. Vehicles: twice as far
  LOST_LOOKS, LOST_S = 4, 1.0  # as in ObjectTracker
  FRAMES_PER_LOOK = 2  # at 20 Hz. It goes before the other networks, so it gets its 10 looks a second if one takes the comma 55 ms or less
  LATE_FRAMES = 2  # a guess: 100 ms, since nobody has timed it on a comma

  def __init__(self, seed: int, weather: str = "day") -> None:
    self.rng = np.random.default_rng(seed)
    self.reach = RANGE_M["pedestrian"][weather] / RANGE_M["pedestrian"]["day"]
    self.errors: dict[str, _Seen] = {}
    self.nobody: list[dict] = []  # false people
    self.tracks: dict[tuple[str, str], dict] = {}
    self.next_id = 0
    self.frame = 0
    self.on_the_way: deque[list[dict]] = deque([[]] * self.LATE_FRAMES, maxlen=self.LATE_FRAMES + 1)
    self.cones: list[dict] = []  # from the last look
    self.cone_look, self.cone_frame = 0, -self.NEAR_CONES_FRAMES

  def _view(self, look: int, v_ego: float) -> str:
    if v_ego > FAST_V:
      return ("far", "near", "far", "wide")[look % 4]
    return ("near", "wide")[look % 2]

  def update(self, objects: list[dict], ego_d: float, v_ego: float) -> list[dict]:
    if self.frame % self.FRAMES_PER_LOOK == 0:
      self._look(self._view(self.frame // self.FRAMES_PER_LOOK, v_ego), [o for o in objects if o["kind"] != "cone"], ego_d, v_ego)
    if self.frame % self.CONE_FRAMES == self.CONE_FRAMES // 2:
      if self.frame - self.cone_frame < self.NEAR_CONES_FRAMES or self.frame // self.CONE_FRAMES % 2 == 0:
        self._look_for_cones(self.cone_look, [o for o in objects if o["kind"] == "cone"], ego_d, v_ego)
        self.cone_look += 1
        if self.cones:
          self.cone_frame = self.frame
    self.frame += 1
    self.on_the_way.append([{k: v for k, v in tr.items() if k not in ("t", "missed")} for tr in self.tracks.values()] + self.cones)
    return self.on_the_way[0]

  def _false_people(self, t: float, v_ego: float) -> dict[str, tuple[str, float, float, float, float]]:
    def draw(values: tuple) -> float:
      return float(np.interp(self.rng.random(), self.FALSE_SHARES, values))

    for ahead, chance in ((False, self.FALSE_PEOPLE), (True, self.FALSE_PEOPLE_AHEAD)):
      if self.rng.random() < chance:
        side = self.rng.uniform(-1.6, 1.6) if ahead else self.rng.choice([-1, 1]) * draw(self.FALSE_SIDE_M)
        error = _Seen(self.rng)
        error.always = np.zeros(2)  # it is in the measured positions already
        self.nobody.append({"name": f"nobody{self.frame}{ahead}", "gap": draw(self.FALSE_AHEAD_M), "side": float(side),
                            "t": t, "until": t + draw(self.FALSE_LAST_S), "error": error})
    found = {}
    for one in self.nobody:
      one["gap"] -= v_ego * (t - one["t"])
      new, one["t"] = one["t"] == t, t
      error = self.FALSE_JUMPS * one["error"].look(t, 1.0)[0]
      if one["gap"] > 2.0 and (new or self.rng.random() < self.FALSE_SEEN):
        _, spread, side_spread, _, _ = (float(np.interp(one["gap"], self.FAR_M, row)) for row in self.PEOPLE)
        found[one["name"]] = ("pedestrian", float(one["gap"] * max(0.3, 1.0 + spread * error[0])), float(one["side"] + side_spread * error[1]),
                              spread * one["gap"], side_spread)
    self.nobody = [one for one in self.nobody if t < one["until"] and one["gap"] > 2.0]
    return found

  def _look_for_cones(self, look: int, cones: list[dict], ego_d: float, v_ego: float) -> None:
    near, self.cones = look % (4 if v_ego > FAST_V else 2) == 1, []
    for obj in cones:
      distance, side = obj["gap"] + RADAR_TO_CAMERA, obj["d"] - ego_d
      if distance < (3.0 if near else 8.0) or abs(side) > (0.55 if near else 0.27) * distance:
        continue
      bias, spread, side_spread, far_chance, near_chance = (float(np.interp(distance / self.reach, self.CONE_M, r)) for r in self.CONES)
      error, seen = self.errors.setdefault(obj["name"], _Seen(self.rng)).look(self.frame * DT_MODEL, near_chance if near else far_chance)
      if seen:
        self.next_id += 1
        self.cones.append({"trackId": self.next_id, "class": "cone", "prob": 0.7, "vLead": 0.0, "vLat": 0.0,
                           "dRelStd": spread * distance, "yRelStd": side_spread,
                           "dRel": float(distance * max(0.3, 1.0 + bias + spread * error[0])), "yRel": float(side + side_spread * error[1])})

  def _look(self, view: str, objects: list[dict], ego_d: float, v_ego: float) -> None:
    t = self.frame * DT_MODEL
    found: dict[str, tuple[str, float, float, float, float]] = {}  # class, position and how sure the detector says it is
    for obj in objects:
      cls = self.CLASSES.get(obj["kind"], "vehicle")
      distance, side = obj["gap"] + RADAR_TO_CAMERA, obj["d"] - ego_d
      if distance > self.VIEW_M[view] * (2.0 if cls == "vehicle" else 1.0) or abs(side) > self.SIDE[view] * distance:
        continue
      table = self.VEHICLES if cls == "vehicle" else self.PEOPLE
      bias, spread, side_spread, far, near = (float(np.interp(distance / self.reach, self.FAR_M, row)) for row in table)
      chance = near if view == "near" else far
      if cls == "animal":
        chance = min(chance, self.ANIMAL_FOUND)
      if cls == "debris":
        zoom = 1.0 if view == "far" else 1.0 / 2.1
        chance = 0.0 if view == "wide" else float(np.interp(zoom * self.DEBRIS_PX_M * self.reach / distance, self.DEBRIS_PX, self.DEBRIS_FOUND))
      error, seen = self.errors.setdefault(obj["name"], _Seen(self.rng)).look(t, chance)
      if seen:
        d, y = distance * max(0.3, 1.0 + bias + spread * error[0]), side + side_spread * error[1]
        found[obj["name"]] = cls, float(d), float(y), spread * distance, side_spread
    if view == "far":
      found |= self._false_people(t, v_ego)

    for (track_view, name), tr in list(self.tracks.items()):
      if track_view == view and name not in found:
        tr["missed"] += 1
      if tr["missed"] > self.LOST_LOOKS or t - tr["t"] > self.LOST_S:
        del self.tracks[track_view, name]
    for name, (cls, d, y, d_std, y_std) in found.items():
      tr = self.tracks.get((view, name))
      if tr is None:
        self.next_id += 1
        tr = self.tracks[view, name] = {"trackId": self.next_id, "class": cls, "prob": 0.85, "vLead": max(0.0, v_ego), "vLat": 0.0}
      else:
        past = max(t - tr["t"], 1e-3)
        tr.update(vLead=max(0.0, v_ego + (d - tr["dRel"]) / past), vLat=(y - tr["yRel"]) / past)
      tr.update(dRel=d, yRel=y, dRelStd=d_std, yRelStd=y_std, t=t, missed=0)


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
    self.detector = Detector(sc.seed, sc.weather)
    self.road_obstacles, self.in_lane_pass = RoadObstacles(), InLanePass()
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
    msg = custom.HelioraObjectTracks.new_message(available=True, frameAgeMs=CAMERA_DELAY_S * 1e3)
    msg.tracks = self.detector.update(vehicles + small, ego.d, ego.v)
    self.reported.update(o["name"] for o in small if o["kind"] == "cone" and self.detector.errors.get(o["name"]) is not None)
    self.reported.update(name for _, name in self.detector.tracks)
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
    self.shift = 0.0
    if "HelioraLateralBuffer" in self.options:
      left, right = (SimpleNamespace(x=[0.0, 200.0], y=[ego.d + side] * 2) for side in (-LANE_M / 2, LANE_M / 2))
      self.road_obstacles.update(sm["helioraObjectTracks"], ego.v, *lane_middle(left, right))
      offset = self.in_lane_pass.update((), left, right, ego.v, DT_MODEL, self.road_obstacles.to_pass())
      self.shift = eval_lateral_buffer(self.stack, sm["carState"], DT_MODEL, LANE_M, requested_offset=offset)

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
