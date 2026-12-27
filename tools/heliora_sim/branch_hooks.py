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
  uae_module: Any = None
  long_safety_obj: Any = None
  long_safety_supported: bool = False
  perception_mode: str = "realistic"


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
  uae_mod, uae_features = _probe_uae_module()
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

  return BranchStack(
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
    detected_features=lat_features + uae_features,
    lateral_buffer_obj=buf_obj,
    lane_geometry_cls=lane_geom_cls,
    camera_offset_supported=cam_offset_ok,
    camera_offset_helper_cls=cam_helper_cls,
    uae_module=uae_mod,
    long_safety_obj=long_safety_obj,
    long_safety_supported=long_safety_supported,
    perception_mode="realistic",
  )


def eval_lateral_buffer(stack: BranchStack, CS: Any, dt: float, lane_width: float = 3.65,
                        lane_change_active: bool = False,
                        left_threat_scale: float | None = None,
                        right_threat_scale: float | None = None,
                        keep_away_during_lane_change: bool = False,
                        left_side_collision: bool = False,
                        right_side_collision: bool = False) -> float:
  """Call branch's LateralBufferController if present, returning desired lateral shift in meters (+ = left)."""
  obj = stack.lateral_buffer_obj
  if obj is None:
    return 0.0
  try:
    if stack.lane_geometry_cls is not None:
      half_w = lane_width / 2.0
      lanes = stack.lane_geometry_cls(
        left_lane_y=-half_w,
        left_lane_prob=0.95,
        right_lane_y=half_w,
        right_lane_prob=0.95,
        left_road_edge_y=-lane_width * 1.5,
        left_road_edge_std=0.2,
        right_road_edge_y=lane_width * 1.5,
        right_road_edge_std=0.2,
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
