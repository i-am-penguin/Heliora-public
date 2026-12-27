"""RTX 3090 GPU Vision-in-the-Loop Harness using openpilot's MetaDrive bridge (tools/sim).

Runs the REAL openpilot vision model (modeld) + calibrationd + controlsd + selfdrived against
MetaDrive rendering comma four dual cameras (rgb_road + rgb_wide) on CUDA, plus optional
Tesla HW4 side/rear cameras (--multicam) and UAE visual conditions (sand/haze/night/glare/wear).

Returns the exact same metrics dictionary schema as tools/heliora_sim/scenarios.py so reports
are 100% compatible with sim_suite.sh and batch_runner.py.
"""
from __future__ import annotations

import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from tools.heliora_sim.generator import FullScenarioSpec, to_metadrive_config
from tools.heliora_sim.gpu_harness.cameras import (
  COMMA_H,
  COMMA_W,
  TESLA_HW4_CAMERA_RIG,
  MultiCamPublisher,
  apply_visual_conditions,
  comma_camera_specs,
)


def is_metadrive_available() -> bool:
  try:
    import metadrive  # noqa: F401
    return True
  except Exception:
    return False


def build_metadrive_env_config(spec: FullScenarioSpec, multicam: bool = False,
                               high_quality: bool = False) -> dict[str, Any]:
  """Build a full MetaDrive environment config dictionary for a FullScenarioSpec."""
  from metadrive.component.map.pg_map import MapGenerateMethod
  from metadrive.component.sensors.base_camera import _cuda_enable
  from openpilot.tools.sim.bridge.metadrive.metadrive_common import (
    CopyRamRGBCamera,
    RGBCameraRoad,
    RGBCameraWide,
  )

  md_cfg = to_metadrive_config(spec)
  md_cfg["map_config"]["type"] = MapGenerateMethod.PG_MAP_FILE

  sensors: dict[str, tuple[Any, int, int]] = {
    "rgb_road": (RGBCameraRoad, COMMA_W, COMMA_H),
    "rgb_wide": (RGBCameraWide, COMMA_W, COMMA_H),
  }

  if multicam:
    for cam in TESLA_HW4_CAMERA_RIG:
      class _TeslaCam(CopyRamRGBCamera):
        _fov = cam.fov_deg
        def __init__(self, *args, **kwargs):
          super().__init__(*args, **kwargs)
          lens = self.get_lens()
          lens.setFov(self._fov)
          lens.setNear(0.1)
      sensors[cam.name] = (_TeslaCam, cam.width, cam.height)

  return {
    "use_render": False,
    "vehicle_config": {
      "enable_reverse": False,
      "render_vehicle": False,
      "image_source": "rgb_road",
    },
    "sensors": sensors,
    "image_on_cuda": bool(_cuda_enable),
    "image_observation": True,
    "interface_panel": [],
    "out_of_route_done": False,
    "on_continuous_line_done": False,
    "crash_vehicle_done": True,
    "crash_object_done": True,
    "arrive_dest_done": False,
    "traffic_density": md_cfg["traffic_density"],
    "map_config": md_cfg["map_config"],
    "decision_repeat": 1,
    "physics_world_step_size": 0.05,  # 20 Hz modeld frame rate (5 ticks per 100 Hz)
    "preload_models": False,
    "show_logo": False,
    "anisotropic_filtering": bool(high_quality),
  }


def run_metadrive_scenario(
  spec: FullScenarioSpec,
  target_repo: str | Path,
  multicam: bool = False,
  high_quality: bool = False,
  launch_openpilot: bool = True,
) -> dict[str, Any]:
  """Execute one FullScenarioSpec with MetaDrive + real openpilot modeld vision in the loop."""
  if not is_metadrive_available():
    raise RuntimeError("MetaDrive is not installed in this Python environment. Install on your RTX 3090 WSL2 PC via scripts/windows/run_heliora_sim_3090.ps1.")

  from metadrive.envs.metadrive_env import MetaDriveEnv
  from panda3d.core import Vec3
  from openpilot.cereal import messaging
  from openpilot.tools.sim.bridge.metadrive.metadrive_process import apply_metadrive_patches
  from openpilot.tools.sim.lib.camerad import Camerad

  env_cfg = build_metadrive_env_config(spec, multicam=multicam, high_quality=high_quality)
  arrive_dest_done = env_cfg.pop("arrive_dest_done", True)
  apply_metadrive_patches(arrive_dest_done)
  road_cam_spec, wide_cam_spec = comma_camera_specs(spec.mount)

  op_proc: subprocess.Popen[Any] | None = None
  mc_pub = MultiCamPublisher(enabled=multicam)
  env = MetaDriveEnv(env_cfg)
  camerad = Camerad(dual_camera=True)

  try:
    if launch_openpilot:
      launch_script = Path(target_repo) / "openpilot" / "tools" / "sim" / "launch_openpilot.sh"
      env_vars = os.environ.copy()
      env_vars["SIMULATION"] = "1"
      env_vars["PASSIVE"] = "0"
      env_vars["NOSENSOR"] = "1"
      op_proc = subprocess.Popen(["bash", str(launch_script)], cwd=str(target_repo), env=env_vars)
      time.sleep(3.0)

    sm = messaging.SubMaster(["carState", "controlsState", "modelV2", "selfdriveState"])
    env.reset(seed=0)

    # Apply CameraMount extrinsics (pitch/yaw/roll/lateral offset) to comma cameras
    ego = env.agent
    road_sensor = env.engine.get_sensor("rgb_road")
    wide_sensor = env.engine.get_sensor("rgb_wide")
    c_pos = Vec3(*road_cam_spec.pos_xyz)
    c_hpr = Vec3(*road_cam_spec.hpr_deg)
    road_sensor.cam.reparentTo(ego.origin)
    road_sensor.cam.setPos(c_pos)
    road_sensor.cam.setHpr(c_hpr)
    wide_sensor.cam.reparentTo(ego.origin)
    wide_sensor.cam.setPos(Vec3(*wide_cam_spec.pos_xyz))
    wide_sensor.cam.setHpr(Vec3(*wide_cam_spec.hpr_deg))

    if multicam:
      for tcam in TESLA_HW4_CAMERA_RIG:
        s = env.engine.get_sensor(tcam.name)
        s.cam.reparentTo(ego.origin)
        s.cam.setPos(Vec3(*tcam.pos_xyz))
        s.cam.setHpr(Vec3(*tcam.hpr_deg))

    dt = 0.05
    n_steps = int(round(spec.duration_s / dt))
    lat_devs: list[float] = []
    lat_jerks: list[float] = []
    speeds_kph: list[float] = []
    lane_departures = 0
    was_departed = False
    disengagements = 0
    prev_lat_a = 0.0
    collision = False
    min_gap_m: float | None = None

    for step in range(n_steps):
      t = step * dt
      road_rgb = apply_visual_conditions(road_sensor.get_rgb_array_cpu(), spec.env, step)
      wide_rgb = apply_visual_conditions(wide_sensor.get_rgb_array_cpu(), spec.env, step)
      camerad.cam_send_yuv_road(camerad.rgb_to_yuv(road_rgb))
      camerad.cam_send_yuv_wide_road(camerad.rgb_to_yuv(wide_rgb))

      if multicam:
        cam_shapes = {}
        for tcam in TESLA_HW4_CAMERA_RIG:
          arr = apply_visual_conditions(env.engine.get_sensor(tcam.name).get_rgb_array_cpu(), spec.env, step)
          cam_shapes[tcam.name] = arr.shape
        mc_pub.publish_step(t, cam_shapes, [])

      sm.update(50)
      steer_norm = 0.0
      accel_norm = 0.2
      if sm.updated["controlsState"]:
        cs = sm["controlsState"]
        steer_norm = float(np.clip(getattr(cs, "curvature", 0.0) * 12.0, -1.0, 1.0))
      if sm.updated["selfdriveState"] and not sm["selfdriveState"].enabled and step > 40:
        disengagements += 1

      _, _, terminated, truncated, info = env.step([steer_norm, accel_norm])
      if info.get("crash_vehicle") or info.get("crash_object"):
        collision = True
        min_gap_m = -0.1

      lane = ego.lane
      if lane is not None:
        _, lat_pos = lane.local_coordinates(ego.position)
        lat_dev = float(lat_pos)
      else:
        lat_dev = 0.0
      lat_devs.append(lat_dev)
      v_ms = float(ego.speed)
      speeds_kph.append(v_ms * 3.6)

      heading_diff = getattr(ego, "heading_diff", 0.0)
      lat_a = v_ms * float(heading_diff) if isinstance(heading_diff, (int, float)) else 0.0
      lat_jerks.append((lat_a - prev_lat_a) / dt)
      prev_lat_a = lat_a

      dep = abs(lat_dev) > (spec.road.lane_width_m - 1.978) / 2.0
      if dep and not was_departed:
        lane_departures += 1
      was_departed = dep

      if terminated or truncated or collision:
        break

    lat_dev_rms = float(np.sqrt(np.mean(np.square(lat_devs)))) if lat_devs else 0.0
    lat_dev_max = float(np.max(np.abs(lat_devs))) if lat_devs else 0.0
    lat_jerk_rms = float(np.sqrt(np.mean(np.square(lat_jerks)))) if lat_jerks else 0.0
    lat_jerk_max = float(np.max(np.abs(lat_jerks))) if lat_jerks else 0.0

    status = "PASS"
    reasons: list[str] = []
    if collision:
      status = "FAIL"
      reasons.append("collision")
    if disengagements > 0:
      status = "FAIL"
      reasons.append(f"disengagements={disengagements}")
    if lane_departures > 0:
      status = "FAIL"
      reasons.append(f"lane_departures={lane_departures}")
    if lat_dev_max > spec.criteria.max_lat_dev_pass_m and status != "FAIL":
      status = "WARN"
      reasons.append(f"lat_dev_max {lat_dev_max:.3f} m > {spec.criteria.max_lat_dev_pass_m:.2f} m")

    return {
      "scenario": spec.scenario_id,
      "category": spec.category,
      "description": spec.description,
      "backend": "metadrive_gpu_modeld",
      "multicam": multicam,
      "duration_s": spec.duration_s,
      "v_cruise_kph": spec.v_cruise_kph,
      "speed_min_kph": round(min(speeds_kph), 2) if speeds_kph else 0.0,
      "speed_max_kph": round(max(speeds_kph), 2) if speeds_kph else 0.0,
      "lat_dev_rms_m": round(lat_dev_rms, 4),
      "lat_dev_max_m": round(lat_dev_max, 4),
      "lane_departures": lane_departures,
      "lat_jerk_rms_mps3": round(lat_jerk_rms, 4),
      "lat_jerk_max_mps3": round(lat_jerk_max, 4),
      "long_jerk_rms_mps3": 0.0,
      "disengagements": disengagements,
      "min_gap_m": round(min_gap_m, 3) if min_gap_m is not None else None,
      "steady_gap_m": None,
      "max_lateral_buffer_m": 0.0,
      "can_frames_sent": 0,
      "status": status,
      "notes": "; ".join(reasons) if reasons else "OK (MetaDrive GPU + modeld)",
    }
  finally:
    mc_pub.close()
    try:
      env.close()
    except Exception:
      pass
    if op_proc is not None:
      op_proc.terminate()
      try:
        op_proc.wait(timeout=5)
      except Exception:
        op_proc.kill()
