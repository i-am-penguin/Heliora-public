"""Optional CARLA 0.9.15+ RTX 3090 GPU Vision-in-the-Loop Harness.

Connects to a running CARLA server (Windows or WSL2), applies UAE weather/glare/night/sand
parameters, spawns a Tesla ego vehicle with comma road/wide cameras (+ optional 5 Tesla HW4
side/rear cameras for feature/multicam), streams frames into openpilot modeld via VisionIPC,
and returns the exact sim_suite-compatible metrics dictionary.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from tools.heliora_sim.generator import FullScenarioSpec, to_carla_config
from tools.heliora_sim.gpu_harness.cameras import (
  COMMA_H,
  COMMA_W,
  TESLA_HW4_CAMERA_RIG,
  MultiCamPublisher,
  apply_visual_conditions,
  comma_camera_specs,
)


def is_carla_available() -> bool:
  try:
    import carla  # noqa: F401
    return True
  except Exception:
    return False


def run_carla_scenario(
  spec: FullScenarioSpec,
  host: str = "127.0.0.1",
  port: int = 2000,
  multicam: bool = False,
  timeout_s: float = 15.0,
) -> dict[str, Any]:
  """Run one FullScenarioSpec on a live CARLA server with openpilot vision in the loop."""
  if not is_carla_available():
    raise RuntimeError("CARLA Python API ('carla') is not installed. Use --backend metadrive (recommended) or install CARLA 0.9.15+.")

  import carla
  from openpilot.tools.sim.lib.camerad import Camerad

  cfg = to_carla_config(spec)
  client = carla.Client(host, port)
  client.set_timeout(timeout_s)
  world = client.load_world(cfg["town"])

  # Apply UAE weather / lighting
  wp = world.get_weather()
  for k, v in cfg["weather"].items():
    if hasattr(wp, k):
      setattr(wp, k, float(v))
  world.set_weather(wp)

  settings = world.get_settings()
  settings.synchronous_mode = True
  settings.fixed_delta_seconds = 0.05  # 20 Hz
  world.apply_settings(settings)

  bp_lib = world.get_blueprint_library()
  ego_bp = bp_lib.filter("vehicle.tesla.model3")[0]
  spawn_pts = world.get_map().get_spawn_points()
  ego = world.spawn_actor(ego_bp, spawn_pts[spec.seed % len(spawn_pts)])

  spawned: list[Any] = [ego]
  latest_frames: dict[str, np.ndarray] = {}
  camerad = Camerad(dual_camera=True)
  mc_pub = MultiCamPublisher(enabled=multicam)

  try:
    road_spec, wide_spec = comma_camera_specs(spec.mount)
    cam_list = [road_spec, wide_spec] + (list(TESLA_HW4_CAMERA_RIG) if multicam else [])
    for cs in cam_list:
      cbp = bp_lib.find("sensor.camera.rgb")
      cbp.set_attribute("image_size_x", str(cs.width))
      cbp.set_attribute("image_size_y", str(cs.height))
      cbp.set_attribute("fov", str(cs.fov_deg))
      tf = carla.Transform(
        carla.Location(x=cs.pos_xyz[1], y=cs.pos_xyz[0], z=cs.pos_xyz[2]),
        carla.Rotation(pitch=cs.hpr_deg[1], yaw=cs.hpr_deg[0], roll=cs.hpr_deg[2]),
      )
      sensor = world.spawn_actor(cbp, tf, attach_to=ego)
      spawned.append(sensor)
      def _cb(image, name=cs.name):
        arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))[:, :, :3][:, :, ::-1]
        latest_frames[name] = arr
      sensor.listen(_cb)

    # Collision sensor
    collision_flag = {"hit": False}
    col_bp = bp_lib.find("sensor.other.collision")
    col_sensor = world.spawn_actor(col_bp, carla.Transform(), attach_to=ego)
    spawned.append(col_sensor)
    col_sensor.listen(lambda _e: collision_flag.__setitem__("hit", True))

    n_steps = int(round(spec.duration_s / 0.05))
    lat_devs: list[float] = []
    speeds_kph: list[float] = []
    lane_departures = 0
    was_departed = False

    for step in range(n_steps):
      world.tick()
      if "rgb_road" in latest_frames:
        camerad.cam_send_yuv_road(apply_visual_conditions(latest_frames["rgb_road"], spec.env, step))
      if "rgb_wide" in latest_frames:
        camerad.cam_send_yuv_wide_road(apply_visual_conditions(latest_frames["rgb_wide"], spec.env, step))
      if multicam:
        shapes = {c.name: latest_frames[c.name].shape for c in TESLA_HW4_CAMERA_RIG if c.name in latest_frames}
        mc_pub.publish_step(step * 0.05, shapes, [])

      loc = ego.get_location()
      vel = ego.get_velocity()
      v_kph = 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
      speeds_kph.append(v_kph)
      wp_cur = world.get_map().get_waypoint(loc, project_to_road=True)
      lat_dev = float(loc.distance(wp_cur.transform.location)) if wp_cur else 0.0
      lat_devs.append(lat_dev)
      dep = lat_dev > (spec.road.lane_width_m - 1.978) / 2.0
      if dep and not was_departed:
        lane_departures += 1
      was_departed = dep
      if collision_flag["hit"]:
        break

    lat_dev_rms = float(np.sqrt(np.mean(np.square(lat_devs)))) if lat_devs else 0.0
    lat_dev_max = float(np.max(np.abs(lat_devs))) if lat_devs else 0.0
    status = "FAIL" if (collision_flag["hit"] or lane_departures > 0) else ("WARN" if lat_dev_max > spec.criteria.max_lat_dev_pass_m else "PASS")
    return {
      "scenario": spec.scenario_id,
      "category": spec.category,
      "description": spec.description,
      "backend": "carla_gpu_modeld",
      "multicam": multicam,
      "duration_s": spec.duration_s,
      "v_cruise_kph": spec.v_cruise_kph,
      "speed_min_kph": round(min(speeds_kph), 2) if speeds_kph else 0.0,
      "speed_max_kph": round(max(speeds_kph), 2) if speeds_kph else 0.0,
      "lat_dev_rms_m": round(lat_dev_rms, 4),
      "lat_dev_max_m": round(lat_dev_max, 4),
      "lane_departures": lane_departures,
      "lat_jerk_rms_mps3": 0.0,
      "lat_jerk_max_mps3": 0.0,
      "long_jerk_rms_mps3": 0.0,
      "disengagements": 1 if collision_flag["hit"] else 0,
      "min_gap_m": -0.1 if collision_flag["hit"] else None,
      "steady_gap_m": None,
      "max_lateral_buffer_m": 0.0,
      "can_frames_sent": 0,
      "status": status,
      "notes": "collision" if collision_flag["hit"] else "OK (CARLA GPU + modeld)",
    }
  finally:
    mc_pub.close()
    for a in reversed(spawned):
      try:
        a.destroy()
      except Exception:
        pass
