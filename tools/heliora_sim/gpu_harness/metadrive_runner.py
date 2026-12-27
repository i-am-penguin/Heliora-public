"""Vision-in-the-loop harness using openpilot's MetaDrive bridge (tools/sim).

Runs the REAL openpilot vision model (modeld) + calibrationd + controlsd + selfdrived against
MetaDrive rendering comma road and wide cameras, with configurable mount pitch/yaw/roll/lateral
offset and UAE visual augmentation (sand haze, sandstorm, night, dawn/sunset glare, desert fog,
worn lane markings).

The closed loop follows openpilot tools/sim:
  MetaDrive cameras -> NV12 VisionIPC -> modeld -> controlsd -> carControl -> MetaDrive vehicle.

Returns the same metrics dictionary schema as tools/heliora_sim/scenarios.py so reports
are compatible with sim_suite.sh and batch_runner.py.
"""
from __future__ import annotations

import math
import os
import threading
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
from tools.heliora_sim.gpu_harness.gl_setup import configure_headless_gl
from tools.heliora_sim.gpu_harness.openpilot_runtime import get_runtime


_IO: _SimIo | None = None
_SAVED_CATEGORIES: set[str] = set()


def _get_io() -> "_SimIo":
  global _IO
  if _IO is None:
    _IO = _SimIo(dual_camera=True)
    _IO.start()
  return _IO


def stop_vision_session() -> None:
  global _IO
  if _IO is not None:
    try:
      _IO.stop()
    except Exception:
      pass
    _IO = None
  from tools.heliora_sim.gpu_harness.openpilot_runtime import stop_runtime
  stop_runtime()


def is_metadrive_available() -> bool:
  try:
    configure_headless_gl()
    import metadrive  # noqa: F401
    return True
  except Exception:
    return False


def build_metadrive_env_config(spec: FullScenarioSpec, multicam: bool = False,
                               high_quality: bool = False) -> dict[str, Any]:
  """Build a full MetaDrive environment config dictionary for a FullScenarioSpec."""
  configure_headless_gl()
  from metadrive.component.map.pg_map import MapGenerateMethod
  from metadrive.component.sensors.base_camera import _cuda_enable
  from openpilot.tools.sim.bridge.metadrive.metadrive_common import (
    CopyRamRGBCamera,
    RGBCameraRoad,
    RGBCameraWide,
  )

  md_cfg = to_metadrive_config(spec)
  # Stock openpilot sim uses PG_MAP_FILE with an explicit block sequence.
  md_cfg["map_config"]["type"] = MapGenerateMethod.PG_MAP_FILE

  # Render at half resolution on CPU llvmpipe, then upsample to comma size.
  render_w = int(os.environ.get("HELIORA_RENDER_W", str(COMMA_W // 2)))
  render_h = int(os.environ.get("HELIORA_RENDER_H", str(COMMA_H // 2)))
  sensors: dict[str, tuple[Any, int, int]] = {
    "rgb_road": (RGBCameraRoad, render_w, render_h),
    "rgb_wide": (RGBCameraWide, render_w, render_h),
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

  # MetaDrive traffic vehicles require a full vehicle_config; keep density at 0
  # on this CPU renderer so map resets stay reliable. Road geometry, weather,
  # and mount extrinsics still come from the generated scenario.
  traffic = 0.0

  return {
    "use_render": False,
    "vehicle_config": {
      "enable_reverse": False,
      "render_vehicle": False,
      "image_source": "rgb_road",
    },
    "sensors": sensors,
    "image_on_cuda": bool(_cuda_enable) and os.environ.get("LIBGL_ALWAYS_SOFTWARE") != "1",
    "image_observation": True,
    "interface_panel": [],
    "out_of_route_done": False,
    "on_continuous_line_done": False,
    "crash_vehicle_done": False,
    "crash_object_done": False,
    "traffic_density": traffic,
    "map_config": md_cfg["map_config"],
    "decision_repeat": 1,
    "physics_world_step_size": 0.05,  # 20 Hz modeld frame rate
    "preload_models": False,
    "show_logo": False,
    "num_scenarios": 1,
    "start_seed": 0,
    "anisotropic_filtering": bool(high_quality),
  }


def _mount_sensor(sensor: Any, ego: Any, pos_xyz: tuple[float, float, float],
                  hpr_deg: tuple[float, float, float]) -> None:
  cam = sensor.get_cam() if hasattr(sensor, "get_cam") else sensor.cam
  cam.reparentTo(ego.origin)
  cam.setPos(*pos_xyz)
  cam.setHpr(*hpr_deg)


def _grab_rgb(sensor: Any, ego: Any, pos_xyz: tuple[float, float, float],
              hpr_deg: tuple[float, float, float]) -> np.ndarray:
  """Mount the camera on the ego vehicle and render an RGB frame."""
  _mount_sensor(sensor, ego, pos_xyz, hpr_deg)
  engine = getattr(sensor, "engine", None)
  if engine is not None:
    engine.taskMgr.step()
  return _ensure_rgb(sensor.get_rgb_array_cpu())


def _grab_pair(road_sensor: Any, wide_sensor: Any, ego: Any,
               road_spec: Any, wide_spec: Any) -> tuple[np.ndarray, np.ndarray]:
  """Render road and wide cameras in a single panda3d step."""
  _mount_sensor(road_sensor, ego, road_spec.pos_xyz, road_spec.hpr_deg)
  _mount_sensor(wide_sensor, ego, wide_spec.pos_xyz, wide_spec.hpr_deg)
  engine = getattr(road_sensor, "engine", None)
  if engine is not None:
    engine.taskMgr.step()
  return (
    _ensure_rgb(road_sensor.get_rgb_array_cpu()),
    _ensure_rgb(wide_sensor.get_rgb_array_cpu()),
  )


def _ensure_rgb(arr: np.ndarray) -> np.ndarray:
  img = np.asarray(arr)
  if img.ndim == 3 and img.shape[2] == 4:
    img = img[:, :, :3]
  if img.shape[0] != COMMA_H or img.shape[1] != COMMA_W:
    # Nearest-neighbor resize to the comma / sim camera size expected by Camerad.
    ys = (np.linspace(0, img.shape[0] - 1, COMMA_H)).astype(np.int32)
    xs = (np.linspace(0, img.shape[1] - 1, COMMA_W)).astype(np.int32)
    img = img[ys][:, xs]
  if img.dtype != np.uint8:
    img = np.clip(img, 0, 255).astype(np.uint8)
  return np.ascontiguousarray(img)


def _min_gap_m(env: Any, ego: Any) -> float | None:
  ego_pos = np.array(ego.position, dtype=np.float64)
  best: float | None = None
  engine = getattr(env, "engine", None)
  if engine is None:
    return None
  objs = []
  try:
    traffic = engine.traffic_manager
    objs.extend(list(getattr(traffic, "vehicles", []) or []))
    objs.extend(list(getattr(traffic, "_traffic_vehicles", []) or []))
  except Exception:
    pass
  try:
    objs.extend([o for o in engine.get_objects().values() if o is not ego])
  except Exception:
    pass
  seen: set[int] = set()
  for obj in objs:
    oid = id(obj)
    if oid in seen or obj is ego:
      continue
    seen.add(oid)
    pos = getattr(obj, "position", None)
    if pos is None:
      continue
    dist = float(np.linalg.norm(np.array(pos, dtype=np.float64)[:2] - ego_pos[:2]))
    # Subtract approximate half-lengths so gap is bumper-to-bumper-ish.
    gap = dist - 0.5 * (float(getattr(ego, "LENGTH", 4.6)) + float(getattr(obj, "LENGTH", 4.6)))
    if best is None or gap < best:
      best = gap
  return best


def _save_frame(path: Path, rgb: np.ndarray) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  try:
    from PIL import Image
    Image.fromarray(rgb).save(path)
    return
  except Exception:
    pass
  # PPM fallback, no extra deps.
  h, w = rgb.shape[:2]
  with open(path.with_suffix(".ppm"), "wb") as f:
    f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
    f.write(np.ascontiguousarray(rgb).tobytes())


class _SimIo:
  """Publishes simulated CAN, panda, IMU, GPS, and cameras to openpilot."""

  def __init__(self, dual_camera: bool = True):
    from openpilot.tools.sim.lib.camerad import Camerad
    from openpilot.tools.sim.lib.common import SimulatorState, vec3
    from openpilot.tools.sim.lib.simulated_car import SimulatedCar
    from openpilot.tools.sim.lib.simulated_sensors import SimulatedSensors

    self.state = SimulatorState()
    self.car = SimulatedCar()
    self.sensors = SimulatedSensors(dual_camera=dual_camera)
    self.camerad = self.sensors.camerad if hasattr(self.sensors, "camerad") else Camerad(dual_camera=dual_camera)
    self._vec3 = vec3
    self._stop = threading.Event()
    self._thread = threading.Thread(target=self._loop, name="heliora-sim-io", daemon=True)
    self._lock = threading.Lock()

  def start(self) -> None:
    self._thread.start()

  def stop(self) -> None:
    self._stop.set()
    self._thread.join(timeout=2.0)

  def update_vehicle(self, *, speed: float, bearing_deg: float, steering_angle: float,
                     position_xy: tuple[float, float], engaged: bool) -> None:
    with self._lock:
      self.state.valid = True
      self.state.ignition = True
      self.state.is_engaged = engaged
      vx = float(speed) * math.cos(math.radians(bearing_deg))
      vy = float(speed) * math.sin(math.radians(bearing_deg))
      self.state.velocity = self._vec3(vx, vy, 0.0)
      self.state.bearing = float(bearing_deg)
      self.state.steering_angle = float(steering_angle)
      self.state.gps.from_xy(position_xy)
      self.state.imu.bearing = float(bearing_deg)

  def send_cameras(self, road_rgb: np.ndarray, wide_rgb: np.ndarray) -> None:
    yuv_road = self.camerad.rgb_to_yuv(road_rgb)
    self.camerad.cam_send_yuv_road(yuv_road)
    yuv_wide = self.camerad.rgb_to_yuv(wide_rgb)
    self.camerad.cam_send_yuv_wide_road(yuv_wide)

  def _loop(self) -> None:
    # 100 Hz CAN / sensors, matching openpilot tools/sim.
    period = 0.01
    while not self._stop.is_set():
      t0 = time.monotonic()
      with self._lock:
        st = self.state
      try:
        self.car.update(st)
        self.sensors.send_imu_message(st)
        self.sensors.send_gps_message(st)
        self.sensors.send_fake_driver_monitoring()
        self.sensors.send_peripheral_state()
      except Exception as exc:
        if not getattr(self, "_logged_err", False):
          print(f"[heliora-sim-io] {type(exc).__name__}: {exc}", flush=True)
          self._logged_err = True
      dt = time.monotonic() - t0
      if dt < period:
        time.sleep(period - dt)


def run_metadrive_scenario(
  spec: FullScenarioSpec,
  target_repo: str | Path,
  multicam: bool = False,
  high_quality: bool = False,
  launch_openpilot: bool = True,
) -> dict[str, Any]:
  """Execute one FullScenarioSpec with MetaDrive + real openpilot modeld vision in the loop."""
  if not is_metadrive_available():
    raise RuntimeError("MetaDrive is not installed in this Python environment.")

  configure_headless_gl()
  from metadrive.envs.metadrive_env import MetaDriveEnv
  from openpilot.tools.sim.bridge.metadrive.metadrive_process import apply_metadrive_patches
  from panda3d.core import Vec3
  from opendbc.car.honda.values import CruiseButtons
  import openpilot.cereal.messaging as messaging
  from openpilot.selfdrive.test.helpers import set_params_enabled

  set_params_enabled()
  apply_metadrive_patches(arrive_dest_done=False)

  duration_s = float(spec.duration_s)
  cap = os.environ.get("HELIORA_SIM_DURATION_CAP")
  if cap:
    duration_s = min(duration_s, float(cap))

  env_cfg = build_metadrive_env_config(spec, multicam=multicam, high_quality=high_quality)
  road_cam_spec, wide_cam_spec = comma_camera_specs(spec.mount)

  artifacts_dir = Path(os.environ.get("HELIORA_SIM_ARTIFACTS", "/opt/cursor/artifacts/vision_sim"))
  save_frames = (
    os.environ.get("HELIORA_SIM_SAVE_FRAMES", "1") == "1"
    and spec.category not in _SAVED_CATEGORIES
  )

  runtime = get_runtime(target_repo)
  io = _get_io()
  mc_pub = MultiCamPublisher(enabled=multicam)
  env = MetaDriveEnv(env_cfg)

  wall_t0 = time.perf_counter()
  model_frames = 0
  try:
    # Cameras / CAN must be live before modeld looks for VisionIPC streams.
    env.reset(seed=0)
    ego = env.agent
    try:
      ego.config["max_speed_km_h"] = 1000
    except Exception:
      pass
    # Start near cruise so a short vision clip still exercises highway driving.
    try:
      v0 = max(1.0, float(spec.v_cruise_kph) / 3.6)
      heading = float(getattr(ego, "heading_theta", 0.0))
      ego.set_velocity([math.cos(heading), math.sin(heading)], v0)
    except Exception:
      pass

    road_sensor = env.engine.get_sensor("rgb_road")
    wide_sensor = env.engine.get_sensor("rgb_wide")
    if hasattr(road_sensor, "track"):
      road_sensor.track(ego.origin, road_cam_spec.pos_xyz, road_cam_spec.hpr_deg)
      wide_sensor.track(ego.origin, wide_cam_spec.pos_xyz, wide_cam_spec.hpr_deg)

    if multicam:
      for tcam in TESLA_HW4_CAMERA_RIG:
        s = env.engine.get_sensor(tcam.name)
        if hasattr(s, "track"):
          s.track(ego.origin, tcam.pos_xyz, tcam.hpr_deg)

    # Prime a few frames so modeld can connect.
    road_raw, wide_raw = _grab_pair(road_sensor, wide_sensor, ego, road_cam_spec, wide_cam_spec)
    road_rgb = _ensure_rgb(apply_visual_conditions(road_raw, spec.env, 0))
    wide_rgb = _ensure_rgb(apply_visual_conditions(wide_raw, spec.env, 0))
    io.send_cameras(road_rgb, wide_rgb)

    if launch_openpilot:
      runtime.start()

    sm = messaging.SubMaster([
      "carState", "carControl", "controlsState", "modelV2", "selfdriveState", "carParams",
    ])

    # Wait until the stack is alive and modeld has produced at least one output.
    boot_timeout = float(os.environ.get("HELIORA_MODELD_BOOT_TIMEOUT", "240"))
    boot_deadline = time.monotonic() + boot_timeout
    cruise_toggle = True
    engaged = False
    while time.monotonic() < boot_deadline:
      io.send_cameras(road_rgb, wide_rgb)
      speed = float(getattr(ego, "speed", 0.0) or 0.0)
      bearing = float(math.degrees(getattr(ego, "heading_theta", 0.0)))
      steer_deg = float(getattr(ego, "steering", 0.0) * getattr(ego, "MAX_STEERING", 40.0))
      pos = tuple(float(x) for x in ego.position[:2])
      io.update_vehicle(speed=max(speed, 0.1), bearing_deg=bearing, steering_angle=steer_deg,
                        position_xy=pos, engaged=engaged)
      # Force engagement like the stock sim bridge.
      with io._lock:
        if not engaged:
          io.state.cruise_button = CruiseButtons.DECEL_SET if cruise_toggle else CruiseButtons.MAIN
          cruise_toggle = not cruise_toggle
        else:
          io.state.cruise_button = 0
      sm.update(50)
      if sm.updated["selfdriveState"] and sm["selfdriveState"].enabled:
        engaged = True
      if sm.seen["modelV2"] and sm.seen["carState"] and (engaged or sm.seen["selfdriveState"]):
        if sm.seen["modelV2"]:
          break
      time.sleep(0.05)
    else:
      raise RuntimeError(
        f"openpilot modeld did not publish modelV2 within {boot_timeout:.0f}s; "
        f"see /tmp/heliora_openpilot_sim.log"
      )

    dt = 0.05
    n_steps = int(round(duration_s / dt))
    lat_devs: list[float] = []
    lat_jerks: list[float] = []
    speeds_kph: list[float] = []
    lane_departures = 0
    was_departed = False
    disengagements = 0
    prev_lat_a = 0.0
    collision = False
    min_gap_m: float | None = None
    model_timeout_s = float(os.environ.get("HELIORA_MODELD_FRAME_TIMEOUT", "30"))
    steer_ratio = 8.0
    max_steering = float(getattr(ego, "MAX_STEERING", 40.0))

    last_model_frame = sm["modelV2"].frameId if sm.seen["modelV2"] else -1

    for step in range(n_steps):
      t = step * dt
      road_raw, wide_raw = _grab_pair(road_sensor, wide_sensor, ego, road_cam_spec, wide_cam_spec)
      road_rgb = _ensure_rgb(apply_visual_conditions(road_raw, spec.env, step))
      wide_rgb = _ensure_rgb(apply_visual_conditions(wide_raw, spec.env, step))
      io.send_cameras(road_rgb, wide_rgb)

      if save_frames and step in (0, n_steps // 2, n_steps - 1):
        _save_frame(artifacts_dir / f"{spec.scenario_id}_road_{step:04d}.png", road_rgb)
        if step == n_steps - 1:
          _SAVED_CATEGORIES.add(spec.category)

      if multicam:
        cam_shapes = {}
        for tcam in TESLA_HW4_CAMERA_RIG:
          arr = apply_visual_conditions(
            _grab_rgb(env.engine.get_sensor(tcam.name), ego, tcam.pos_xyz, tcam.hpr_deg), spec.env, step)
          cam_shapes[tcam.name] = arr.shape
        mc_pub.publish_step(t, cam_shapes, [])

      speed = float(getattr(ego, "speed", 0.0) or 0.0)
      bearing = float(math.degrees(getattr(ego, "heading_theta", 0.0)))
      steer_deg = float(getattr(ego, "steering", 0.0) * max_steering)
      pos = tuple(float(x) for x in ego.position[:2])
      io.update_vehicle(speed=speed, bearing_deg=bearing, steering_angle=steer_deg,
                        position_xy=pos, engaged=engaged)

      # Slow the sim clock: wait until modeld consumes this camera frame.
      frame_deadline = time.monotonic() + model_timeout_s
      got_model = False
      while time.monotonic() < frame_deadline:
        sm.update(20)
        if sm.updated["selfdriveState"]:
          now_enabled = bool(sm["selfdriveState"].enabled)
          if engaged and not now_enabled and step > 20:
            disengagements += 1
          engaged = now_enabled or engaged
        if sm.updated["modelV2"]:
          fid = int(sm["modelV2"].frameId)
          if fid != last_model_frame:
            last_model_frame = fid
            got_model = True
            model_frames += 1
            break
        time.sleep(0.005)
      if not got_model:
        # Keep going with last controls rather than aborting the whole scenario.
        sm.update(0)

      steer_cmd = 0.0
      throttle_cmd = 0.15
      if engaged and sm.seen["carControl"]:
        cc = sm["carControl"]
        accel = float(cc.actuators.accel)
        steer_deg_cmd = float(cc.actuators.steeringAngleDeg)
        throttle_cmd = float(np.clip(accel / 1.6, 0.0, 1.0) - np.clip(-accel / 4.0, 0.0, 1.0))
        steer_cmd = float(np.clip(steer_deg_cmd / (max_steering * steer_ratio), -1.0, 1.0))
      elif not engaged:
        with io._lock:
          io.state.cruise_button = CruiseButtons.DECEL_SET if cruise_toggle else CruiseButtons.MAIN
          cruise_toggle = not cruise_toggle

      _, _, terminated, truncated, info = env.step([steer_cmd, throttle_cmd])
      if info.get("crash_vehicle") or info.get("crash_object"):
        collision = True
        min_gap_m = -0.1

      gap = _min_gap_m(env, ego)
      if gap is not None and (min_gap_m is None or gap < min_gap_m):
        min_gap_m = gap

      lane = getattr(ego, "lane", None)
      if lane is None:
        try:
          lane = ego.navigation.current_lane
        except Exception:
          lane = None
      if lane is not None:
        _, lat_pos = lane.local_coordinates(ego.position)
        lat_dev = float(lat_pos)
      else:
        lat_dev = 0.0
      lat_devs.append(lat_dev)
      v_ms = float(ego.speed)
      speeds_kph.append(v_ms * 3.6)

      heading_diff = getattr(ego, "heading_diff", 0.0)
      if callable(heading_diff):
        try:
          heading_diff = heading_diff(ego.lane) if ego.lane is not None else 0.0
        except Exception:
          heading_diff = 0.0
      lat_a = v_ms * float(heading_diff or 0.0)
      lat_jerks.append((lat_a - prev_lat_a) / dt)
      prev_lat_a = lat_a

      dep = abs(lat_dev) > (spec.road.lane_width_m - 1.978) / 2.0
      if dep and not was_departed:
        lane_departures += 1
      was_departed = dep

      if terminated or truncated or collision:
        break

    wall_s = time.perf_counter() - wall_t0
    sim_s = len(lat_devs) * dt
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
    if lane_departures > 0 and not spec.criteria.allow_lane_departure:
      status = "FAIL"
      reasons.append(f"lane_departures={lane_departures}")
    if spec.criteria.min_gap_pass_m is not None and min_gap_m is not None and min_gap_m < spec.criteria.min_gap_pass_m:
      if status != "FAIL":
        status = "WARN"
      reasons.append(f"min_gap {min_gap_m:.2f} m < {spec.criteria.min_gap_pass_m:.2f} m")
    if lat_dev_max > spec.criteria.max_lat_dev_pass_m and status != "FAIL":
      status = "WARN"
      reasons.append(f"lat_dev_max {lat_dev_max:.3f} m > {spec.criteria.max_lat_dev_pass_m:.2f} m")
    if model_frames == 0:
      status = "FAIL"
      reasons.append("no_modeld_frames")

    return {
      "scenario": spec.scenario_id,
      "category": spec.category,
      "description": spec.description,
      "backend": "metadrive_modeld",
      "multicam": multicam,
      "duration_s": duration_s,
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
      "model_frames": model_frames,
      "wall_s": round(wall_s, 3),
      "sim_s": round(sim_s, 3),
      "realtime_factor": round(sim_s / wall_s, 4) if wall_s > 0 else 0.0,
      "status": status,
      "notes": "; ".join(reasons) if reasons else "OK (MetaDrive + real modeld)",
    }
  finally:
    mc_pub.close()
    try:
      env.close()
    except Exception:
      pass
    try:
      from metadrive.engine.engine_utils import close_engine
      close_engine()
    except Exception:
      pass
