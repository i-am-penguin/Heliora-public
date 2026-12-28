"""Load real openpilot + opendbc Tesla Model Y controls from the target branch and probe Heliora features."""
from __future__ import annotations

import importlib
import inspect
import pathlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class BranchStack:
  """Real openpilot + opendbc objects instantiated from the currently checked-out branch."""
  CP: Any
  CI: Any
  VM: Any
  LaC: Any
  LoC: Any
  car_controller: Any
  curve_speed: Any
  desire_helper: Any
  ldw: Any
  clip_curvature: Any
  CarControllerParams: Any
  cereal_log: Any
  car_structs: Any
  juniper_fw_recognized: bool
  detected_features: list[str] = field(default_factory=list)
  lateral_buffer_obj: Any = None
  lane_geometry_cls: Any = None
  camera_offset_supported: bool = False
  camera_offset_helper_cls: Any = None
  camera_offset_max_m: float = 0.0
  mount_envelope_module: Any = None
  uae_module: Any = None
  uae_signs_module: Any = None
  uae_rules_module: Any = None
  multicam_fusion_obj: Any = None
  multicam_protocol_mod: Any = None
  long_safety_obj: Any = None
  long_safety_supported: bool = False
  perception_mode: str = "realistic"
  lane_memory_cls: Any = None
  faded_lines_cls: Any = None
  in_lane_pass_cls: Any = None
  car_planner: Any = None  # set by car_planner.use_car_planner


def _probe_lateral_offset() -> tuple[Any, Any, Any, bool, list[str]]:
  """Auto-detect Heliora lateral-buffer and CameraOffset implementations if present on branch."""
  features: list[str] = []
  buf_obj = None
  lane_geom_cls = None
  cam_helper_cls = None
  cam_offset_supported = False

  # 1. Probe openpilot.selfdrive.modeld.lateral_offset (feature/lateral-buffer) and fallback paths
  candidate_modules = [
    "openpilot.selfdrive.modeld.lateral_offset",
    "openpilot.selfdrive.controls.lib.heliora_lateral_buffer",
    "openpilot.selfdrive.controls.lib.lateral_buffer",
  ]
  for mod_name in candidate_modules:
    try:
      mod = importlib.import_module(mod_name)
      for attr_name in ("LateralBufferController", "HelioraLateralBuffer", "LateralBuffer"):
        cls = getattr(mod, attr_name, None)
        if cls is not None:
          buf_obj = cls()
          features.append(f"{mod_name}.{attr_name}")
          break
      if hasattr(mod, "LaneGeometry"):
        lane_geom_cls = getattr(mod, "LaneGeometry")
      if hasattr(mod, "CameraOffsetHelper"):
        cam_helper_cls = getattr(mod, "CameraOffsetHelper")
        cam_offset_supported = True
        features.append(f"{mod_name}.CameraOffsetHelper")
      if buf_obj is not None:
        break
    except Exception:
      pass

  # 2. Fallback check for CameraOffset param in params_keys.h
  if not cam_offset_supported:
    try:
      repo_root = pathlib.Path(importlib.import_module("openpilot").__file__).resolve().parent.parent
      p = repo_root / "openpilot/common/params_keys.h"
      if p.exists() and "CameraOffset" in p.read_text(errors="ignore"):
        cam_offset_supported = True
        features.append("CameraOffset(params_keys.h)")
    except Exception:
      pass

  return buf_obj, lane_geom_cls, cam_helper_cls, cam_offset_supported, features


def _probe_mount_envelope() -> tuple[Any, float, list[str]]:
  """Auto-detect Heliora mount_envelope and CameraOffset max range if present on branch."""
  features: list[str] = []
  env_mod = None
  cam_max = 0.0
  try:
    lat_mod = importlib.import_module("openpilot.selfdrive.modeld.lateral_offset")
    cam_max = float(getattr(lat_mod, "CAMERA_OFFSET_MAX", 0.3))
  except Exception:
    pass
  try:
    env_mod = importlib.import_module("openpilot.selfdrive.locationd.mount_envelope")
    if hasattr(env_mod, "mount_supported"):
      features.append("openpilot.selfdrive.locationd.mount_envelope")
    else:
      env_mod = None
  except Exception:
    env_mod = None
  return env_mod, cam_max, features


def _probe_uae_module() -> tuple[Any, list[str]]:
  """Auto-detect Heliora UAE localisation modules if present on branch."""
  features: list[str] = []
  uae_mod = None
  for mod_name in (
    "openpilot.selfdrive.heliora.uae",
    "openpilot.selfdrive.controls.lib.uae_rules",
    "openpilot.selfdrive.controls.lib.heliora_uae",
  ):
    try:
      uae_mod = importlib.import_module(mod_name)
      features.append(mod_name)
      break
    except Exception:
      pass
  return uae_mod, features


def _probe_multicam_module() -> tuple[Any, Any, list[str]]:
  """Auto-detect Heliora live multi-camera fusion engine if present on branch."""
  features: list[str] = []
  fusion_obj = None
  proto_mod = None
  try:
    fmod = importlib.import_module("openpilot.system.heliora_multicam.fusion")
    pmod = importlib.import_module("tools.heliora_tapbox.protocol")
    cls = getattr(fmod, "MultiCamFusionEngine", None)
    if cls is not None:
      fusion_obj = cls()
      proto_mod = pmod
      features.append("openpilot.system.heliora_multicam.fusion.MultiCamFusionEngine")
  except Exception:
    pass
  return fusion_obj, proto_mod, features


def load_branch_stack() -> BranchStack:
  """Instantiate real openpilot & opendbc Tesla Model Y control stack from current PYTHONPATH."""
  import os
  import sys
  target = os.environ.get("HELIORA_TARGET_REPO")
  if target:
    # Keep already-imported target-branch openpilot/opendbc. Only ensure the
    # target roots stay ahead of the simulator checkout for any late imports.
    for p in (os.path.join(target, "opendbc_repo"), target):
      if p in sys.path:
        sys.path.remove(p)
      sys.path.insert(0, p)
  from opendbc.car.structs import car as car_structs
  from opendbc.car.tesla.carcontroller import CarController
  from opendbc.car.tesla.fingerprints import FW_VERSIONS
  from opendbc.car.tesla.interface import CarInterface
  from opendbc.car.tesla.values import CAR, CarControllerParams, DBC
  from opendbc.car.vehicle_model import VehicleModel
  from openpilot.cereal import log as cereal_log
  from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
  from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
  from openpilot.selfdrive.controls.lib.drive_helpers import clip_curvature
  from openpilot.selfdrive.controls.lib.latcontrol_angle import LatControlAngle
  from openpilot.selfdrive.controls.lib.ldw import LaneDepartureWarning
  from openpilot.selfdrive.controls.lib.longcontrol import LongControl

  CP = CarInterface.get_non_essential_params(CAR.TESLA_MODEL_Y)
  CP.openpilotLongitudinalControl = True
  CP.steerAtStandstill = True
  CI = CarInterface(CP)
  VM = VehicleModel(CP)
  LaC = LatControlAngle(CP, CI, 0.01)
  LoC = LongControl(CP)
  car_controller = CarController(DBC[CAR.TESLA_MODEL_Y], CP)
  desire_helper = DesireHelper()
  ldw = LaneDepartureWarning()

  eps_fws = FW_VERSIONS[CAR.TESLA_MODEL_Y].get((car_structs.CarParams.Ecu.eps, 0x730, None), [])
  juniper_fw = b"TeMYG4_Main_0.0.0 (92),Y4OC003.11.2" in eps_fws

  buf_obj, lane_geom_cls, cam_helper_cls, cam_offset_ok, lat_features = _probe_lateral_offset()
  mount_env_mod, cam_offset_max_m, mount_features = _probe_mount_envelope()
  if cam_offset_ok and cam_offset_max_m <= 0.0:
    cam_offset_max_m = 0.3
  uae_mod, uae_features = _probe_uae_module()
  uae_signs_mod = None
  uae_rules_mod = None
  try:
    uae_signs_mod = importlib.import_module("openpilot.selfdrive.heliora.uae_signs")
    uae_features.append("openpilot.selfdrive.heliora.uae_signs")
  except Exception:
    pass
  try:
    uae_rules_mod = importlib.import_module("openpilot.selfdrive.heliora.uae_rules")
    uae_features.append("openpilot.selfdrive.heliora.uae_rules")
  except Exception:
    pass
  mc_fusion_obj, mc_proto_mod, mc_features = _probe_multicam_module()
  long_safety_obj = None
  long_safety_supported = False
  try:
    from openpilot.selfdrive.controls.lib.heliora_longitudinal_safety import HelioraLongitudinalSafety
    long_safety_obj = HelioraLongitudinalSafety(
      delay_s=float(getattr(CP, "longitudinalActuatorDelay", 0.15)),
    )
    # Simulator evaluates the overlay enabled, matching HelioraLateralBuffer's
    # sim path. On-car default remains Param OFF.
    long_safety_obj.set_enabled(True)
    long_safety_supported = True
    lat_features = lat_features + ["openpilot.selfdrive.controls.lib.heliora_longitudinal_safety.HelioraLongitudinalSafety"]
  except Exception:
    long_safety_obj = None

  # Instantiate CurveSpeed with UAE conservative tuning if the branch supports it
  cs_sig = inspect.signature(CurveSpeed.__init__)
  if uae_mod is not None and "max_lat_accel" in cs_sig.parameters:
    curve_speed = CurveSpeed(
      0.05,
      max_lat_accel=getattr(uae_mod, "CURVE_MAX_LAT_ACCEL_UAE", 2.3),
      lookahead_time=getattr(uae_mod, "CURVE_LOOKAHEAD_UAE", 7.0),
    )
  else:
    curve_speed = CurveSpeed(0.05)

  try:
    lane_memory_cls = importlib.import_module("openpilot.selfdrive.controls.lib.lane_memory").LaneMemory
  except ImportError:
    lane_memory_cls = None
  try:
    faded_lines_cls = importlib.import_module("openpilot.selfdrive.controls.lib.faded_lines").FadedLines
  except ImportError:
    faded_lines_cls = None
  try:
    in_lane_pass_cls = importlib.import_module("openpilot.selfdrive.modeld.in_lane_pass").InLanePass
  except ImportError:
    in_lane_pass_cls = None

  stack = BranchStack(
    CP=CP,
    CI=CI,
    VM=VM,
    LaC=LaC,
    LoC=LoC,
    car_controller=car_controller,
    curve_speed=curve_speed,
    desire_helper=desire_helper,
    ldw=ldw,
    clip_curvature=clip_curvature,
    CarControllerParams=CarControllerParams,
    cereal_log=cereal_log,
    car_structs=car_structs,
    juniper_fw_recognized=juniper_fw,
    detected_features=lat_features + mount_features + uae_features + mc_features,
    lateral_buffer_obj=buf_obj,
    lane_geometry_cls=lane_geom_cls,
    camera_offset_supported=cam_offset_ok,
    camera_offset_helper_cls=cam_helper_cls,
    camera_offset_max_m=cam_offset_max_m,
    mount_envelope_module=mount_env_mod,
    uae_module=uae_mod,
    uae_signs_module=uae_signs_mod,
    uae_rules_module=uae_rules_mod,
    multicam_fusion_obj=mc_fusion_obj,
    multicam_protocol_mod=mc_proto_mod,
    long_safety_obj=long_safety_obj,
    long_safety_supported=long_safety_supported,
    perception_mode="realistic",
    lane_memory_cls=lane_memory_cls,
    faded_lines_cls=faded_lines_cls,
    in_lane_pass_cls=in_lane_pass_cls,
  )
  # HELIORA_SIM_PLANNER=car brakes with the car's LongitudinalPlanner in every suite.
  # car+safety also turns the HelioraLongitudinalSafety option on.
  planner_mode = os.environ.get("HELIORA_SIM_PLANNER", "")
  if planner_mode in ("car", "car+safety"):
    from tools.heliora_sim.car_planner import use_car_planner
    use_car_planner(stack, long_safety=planner_mode == "car+safety")
  elif planner_mode:
    raise ValueError(f"unknown HELIORA_SIM_PLANNER: {planner_mode}")
  return stack


SIDE_WARNING_GAP_M = 0.7  # assumed: Tesla does not publish when its side-collision warning comes on


def tesla_side_threat(sig: dict, side: str) -> float:
  """Threat from what the car really gets on CAN: a blind-spot flag, and a warning when the vehicle is very close."""
  from openpilot.selfdrive.heliora.tesla_can_vision import vision_from_signals
  gap = sig.get(f"{side}_close_dist")
  warn = gap is not None and gap < SIDE_WARNING_GAP_M
  vision = vision_from_signals({
    f"DAS_blindSpotRear{side.capitalize()}": int(sig[f"{side}_bsm"]),
    "DAS_sideCollisionWarning": (1 if side == "left" else 2) if warn else 0,
  })
  return vision.left_threat_scale if side == "left" else vision.right_threat_scale


def eval_lateral_buffer(stack: BranchStack, CS: Any, dt: float, lane_width: float = 3.65,
                        lane_change_active: bool = False,
                        left_threat_scale: float | None = None,
                        right_threat_scale: float | None = None,
                        keep_away_during_lane_change: bool = False,
                        left_side_collision: bool = False,
                        right_side_collision: bool = False,
                        line_prob: float = 0.95,
                        soft_edges: bool = False,
                        requested_offset: float | None = None) -> float:
  """Call branch's LateralBufferController if present, returning desired lateral shift in meters (+ = left)."""
  obj = stack.lateral_buffer_obj
  if obj is None:
    return 0.0
  try:
    if stack.lane_geometry_cls is not None:
      half_w = lane_width / 2.0
      lanes = stack.lane_geometry_cls(
        left_lane_y=-half_w,
        left_lane_prob=float(line_prob),
        right_lane_y=half_w,
        right_lane_prob=float(line_prob),
        left_road_edge_y=-lane_width * 1.5,
        left_road_edge_std=0.8 if soft_edges else 0.2,
        right_road_edge_y=lane_width * 1.5,
        right_road_edge_std=0.8 if soft_edges else 0.2,
      )
      kwargs = dict(
        enabled=True,
        lat_active=True,
        v_ego=float(CS.vEgo),
        left_blindspot=bool(CS.leftBlindspot) or bool(left_side_collision),
        right_blindspot=bool(CS.rightBlindspot) or bool(right_side_collision),
        lane_change_active=bool(lane_change_active),
        lanes=lanes,
        dt=float(dt),
      )
      if requested_offset is not None:
        kwargs["requested_offset"] = requested_offset
      try:
        res = obj.update(
          **kwargs,
          left_threat_scale=left_threat_scale,
          right_threat_scale=right_threat_scale,
          keep_away_during_lane_change=keep_away_during_lane_change,
          left_side_collision=left_side_collision,
          right_side_collision=right_side_collision,
        )
      except TypeError:
        res = obj.update(**kwargs)
      return float(res) if np.isfinite(res) else 0.0
  except Exception:
    return 0.0
  return 0.0


def eval_multicam_fusion(
  stack: BranchStack,
  CS: Any,
  dt: float,
  lane_width: float = 3.65,
  lane_change_active: bool = False,
  side_tracks: list[dict[str, Any]] | None = None,
  side_lanes: dict[str, Any] | None = None,
  perception_age_ms: float = 20.0,
  comma_center_bias_m: float = 0.0,
) -> tuple[float, float, bool, bool, bool]:
  """
  Evaluate branch's MultiCamFusionEngine + LateralBufferController if present.
  Returns (lat_bias_m, lane_center_correction_m, lc_left_blocked, lc_right_blocked, multicam_active).
  Gracefully falls back to eval_lateral_buffer() on branches without multicam.
  """
  if stack.multicam_fusion_obj is None or stack.multicam_protocol_mod is None or stack.lane_geometry_cls is None:
    lat_bias = eval_lateral_buffer(stack, CS, dt, lane_width, lane_change_active)
    return lat_bias, 0.0, False, False, False

  try:
    pmod = stack.multicam_protocol_mod
    half_w = lane_width / 2.0
    comma_lanes = stack.lane_geometry_cls(
      left_lane_y=-half_w + comma_center_bias_m,
      left_lane_prob=0.95 if abs(comma_center_bias_m) < 0.2 else 0.65,
      right_lane_y=half_w + comma_center_bias_m,
      right_lane_prob=0.95 if abs(comma_center_bias_m) < 0.2 else 0.65,
      left_road_edge_y=-lane_width * 1.5,
      left_road_edge_std=0.2,
      right_road_edge_y=lane_width * 1.5,
      right_road_edge_std=0.2,
    )
    if side_tracks is None and side_lanes is None:
      perc = None
    else:
      tracks = tuple(pmod.SideVehicleTrack(**t) for t in (side_tracks or []))
      lanes_obs = pmod.SideLaneObservation(**(side_lanes or {}))
      perc = pmod.PerceptionPacket(seq_id=1, capture_ts_ns=1, vehicles=tracks, lanes=lanes_obs)

    fused = stack.multicam_fusion_obj.fuse(
      enabled=True,
      comma_lanes=comma_lanes,
      can_left_bsm=bool(CS.leftBlindspot),
      can_right_bsm=bool(CS.rightBlindspot),
      perception=perc,
      perception_age_ms=float(perception_age_ms),
    )

    buf_obj = stack.lateral_buffer_obj
    lat_bias = 0.0
    if buf_obj is not None:
      lat_bias = float(buf_obj.update(
        enabled=True,
        lat_active=True,
        v_ego=float(CS.vEgo),
        left_blindspot=bool(CS.leftBlindspot),
        right_blindspot=bool(CS.rightBlindspot),
        lane_change_active=bool(lane_change_active),
        lanes=fused.lanes,
        dt=float(dt),
        left_threat_scale=fused.left_threat_scale if fused.multicam_active else None,
        right_threat_scale=fused.right_threat_scale if fused.multicam_active else None,
      ))
      if not np.isfinite(lat_bias):
        lat_bias = 0.0

    return (
      lat_bias,
      float(fused.lane_center_correction_m),
      bool(fused.left_lane_change_blocked),
      bool(fused.right_lane_change_blocked),
      bool(fused.multicam_active),
    )
  except Exception:
    lat_bias = eval_lateral_buffer(stack, CS, dt, lane_width, lane_change_active)
    return lat_bias, 0.0, False, False, False
