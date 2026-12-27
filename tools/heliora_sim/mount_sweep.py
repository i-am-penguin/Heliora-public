#!/usr/bin/env python3
"""
Heliora mount-robustness sweep.

Runs the headless 100 Hz Tesla Model Y closed-loop suite (sim/validation) over a grid of
comma mount pitch / yaw / roll / lateral offsets, with the calibration produced by the
*actual* calibrationd Calibrator of the branch under test.

Calibration model:
  * camera odometry is computed on the image warped with the current calibration, so each
    observation is the residual; it is fed back exactly as modeld/calibrationd do on the device.
  * the published rpyCalib is the correction applied to the warp. Residual = mount - published.
  * residual yaw -> heading bias, residual pitch -> lookahead/curvature error (suite model),
    residual roll -> lateral bias h * tan(roll) (derived from the pinhole projection: a roll of
    phi makes every road point appear shifted sideways by h*tan(phi), independent of distance).
  * warp validity: the model input border must stay inside the camera (mount_envelope). On
    branches without mount_envelope, only the narrow camera feeds the main input.
  * calibration status invalid/uncalibrated -> openpilot raises a permanent calibration alert
    and will not engage: counted as FAIL.

Host note: this box has no compiled msgq / libparams_c, so small stand-ins are installed
before importing calibrationd (only used for message plumbing and saved Params).
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

SIM_REPO = Path(os.environ.get("HELIORA_SIM_REPO", "/workspace/heliora-sim"))
CAMERA_HEIGHT = 1.22
MODEL_HZ = 20.0
STOCK_MICI_PITCH = np.array([-0.143101, 0.22235988])
STOCK_YAW = np.array([-0.06912048084718224, 0.06912048084718235])


def install_host_stubs() -> None:
  if "msgq" not in sys.modules:
    try:
      import msgq  # noqa: F401
    except Exception:
      m = types.ModuleType("msgq")
      class IpcError(Exception):
        pass
      class MultiplePublishersError(Exception):
        pass
      for n in ("Poller", "SubSocket", "PubSocket", "SocketEventHandle", "Context"):
        setattr(m, n, type(n, (), {"__init__": lambda self, *a, **k: None}))
      m.IpcError = IpcError
      m.MultiplePublishersError = MultiplePublishersError
      for n in ("fake_event_handle", "drain_sock_raw", "wait_for_one_event"):
        setattr(m, n, lambda *a, **k: [])
      for n in ("toggle_fake_events", "set_fake_prefix", "delete_fake_prefix"):
        setattr(m, n, lambda *a, **k: None)
      m.get_fake_prefix = lambda *a, **k: ""
      sys.modules["msgq"] = m
  if "openpilot.common.params" not in sys.modules:
    try:
      import openpilot.common.params  # noqa: F401
    except OSError:
      pm = types.ModuleType("openpilot.common.params")
      class Params:
        _store: dict = {}
        def __init__(self, *a, **k):
          pass
        def get(self, k, return_default=False):
          return Params._store.get(k)
        def put(self, k, v, block=False):
          Params._store[k] = v
        def get_bool(self, k):
          return bool(Params._store.get(k, False))
        def remove(self, k):
          Params._store.pop(k, None)
      pm.Params = Params
      sys.modules["openpilot.common.params"] = pm


def git_worktree(repo: Path, ref: str) -> Path:
  import tempfile
  subprocess.run(["git", "-C", str(repo), "fetch", "--depth=50", "origin", f"{ref}:refs/remotes/origin/{ref}"],
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  wt = Path(tempfile.mkdtemp(prefix="heliora-mount-wt-"))
  target = f"origin/{ref}" if subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", f"origin/{ref}"],
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0 else ref
  subprocess.run(["git", "-C", str(repo), "worktree", "add", "--detach", "--quiet", str(wt), target], check=True)
  return wt


def calibrate(mount_pitch, mount_yaw, mount_roll, seconds=45.0, bump=None):
  """Run the branch calibrator; returns dict with published rpy, status and convergence times."""
  from openpilot.selfdrive.locationd import calibrationd as cd
  from openpilot.cereal import log
  if not hasattr(cd, "HELIORA_EXTENDED_MOUNT"):
    # host reports device type 'pc'; evaluate the stock comma four (mici) limits instead
    cd.PITCH_LIMITS = STOCK_MICI_PITCH.copy()
  from openpilot.common.transformations.orientation import rot_from_euler

  status_names = {0: "uncalibrated", 1: "calibrated", 2: "invalid", 3: "recalibrating"}
  c = cd.Calibrator(param_put=False)
  n = int(seconds * MODEL_HZ)
  speed = 25.0
  t_warp_ok = None
  t_calibrated = None
  bump_recover_s = None
  bump_step = None
  hist = []
  for i in range(n):
    t = i / MODEL_HZ
    mp, my = mount_pitch, mount_yaw
    if bump is not None and t >= bump["t"]:
      mp = mount_pitch + bump["dpitch"]
      my = mount_yaw + bump["dyaw"]
      if bump_step is None:
        bump_step = i
    true = np.array([0.0, math.radians(mp), math.radians(my)])
    cur = np.asarray(c.get_smooth_rpy(), dtype=float)
    v_dev = rot_from_euler(true) @ np.array([speed, 0.0, 0.0])
    v_obs = rot_from_euler([0.0, cur[1], cur[2]]).T @ v_dev
    c.handle_v_ego(speed)
    c.handle_cam_odom([v_obs[0], v_obs[1], v_obs[2]], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                      [1e-3] * 3, [0.0, 0.0, CAMERA_HEIGHT], [1e-3] * 3)
    if hasattr(c, "handle_device_motion"):
      # orientationNED is NED_from_device = -device_from_calib for pure roll
      c.handle_device_motion([-math.radians(mount_roll), 0.0, 0.0], True)
    pub = np.asarray(c.get_smooth_rpy(), dtype=float)
    err = max(abs(pub[1] - math.radians(mp)), abs(pub[2] - math.radians(my)))
    if bump_step is None or i < bump_step:
      if t_warp_ok is None and err < math.radians(0.3):
        t_warp_ok = t
      if t_calibrated is None and c.cal_status == log.ExtrinsicsCalibration.Status.calibrated:
        t_calibrated = t
    elif bump_recover_s is None and err < math.radians(0.3):
      bump_recover_s = (i - bump_step) / MODEL_HZ
    hist.append((t, np.degrees(pub).tolist(), int(c.cal_status)))
  pub = np.asarray(c.get_smooth_rpy(), dtype=float)
  return {
    "published_rpy_deg": np.degrees(pub).tolist(),
    "status": status_names.get(int(c.cal_status), str(c.cal_status)),
    "t_warp_corrected_s": t_warp_ok,
    "t_calibrated_s": t_calibrated,
    "bump_recover_s": bump_recover_s,
  }


def warp_input_valid(branch_has_envelope, rpy_published, mount_rpy) -> tuple[bool, str]:
  """Check that the model inputs are fully sourced after applying the published calibration."""
  # residual rotation between true mount and published calibration
  from openpilot.common.transformations.orientation import rot_from_euler, euler_from_rot
  # The warp is built from the published rpyCalib; it must fetch pixels that exist in the
  # physically mounted camera. With a converged calibration published == mount, so the
  # sampling geometry is that of the true mount angle.
  resid = np.asarray(mount_rpy, dtype=float)
  if branch_has_envelope:
    from openpilot.selfdrive.locationd import mount_envelope as me
    nm = me.narrow_path_margin(resid)
    wm = me.wide_path_margin(resid)
    if nm >= 0.0:
      return True, "narrow"
    if wm >= 0.0:
      return True, "wide-fallback"
    return False, "cropped"
  # stock: main input from narrow camera, extra input from wide camera
  from openpilot.common.transformations.camera import DEVICE_CAMERAS
  from openpilot.common.transformations.model import get_warp_matrix  # noqa: F401
  dc = DEVICE_CAMERAS[("mici", "os04c10")]
  nm = _margin(resid, dc.narrow_road, False)
  wm = _margin(resid, dc.wide_road, True)
  ok = nm >= 0.0 and wm >= 0.0
  return ok, "narrow" if ok else "cropped"


def _margin(rpy, cam, big):
  from openpilot.common.transformations.model import get_warp_matrix, MEDMODEL_INPUT_SIZE
  w, h = MEDMODEL_INPUT_SIZE
  pts = []
  for x in np.linspace(0, w - 1, 65):
    pts += [(x, 0, 1.0), (x, h - 1, 1.0)]
  for y in np.linspace(0, h - 1, 65):
    pts += [(0, y, 1.0), (w - 1, y, 1.0)]
  p = get_warp_matrix(np.asarray(rpy, float), cam.intrinsics, big) @ np.array(pts).T
  if np.any(p[2] <= 1e-6):
    return -1e3
  uv = p[:2] / p[2]
  return float(np.min(np.minimum.reduce([uv[0], cam.width - 1 - uv[0], uv[1], cam.height - 1 - uv[1]])))


def run_closed_loop(stack, scenarios_mod, physics_mod, pitch, yaw, roll, offset, resid_rpy, name):
  CameraMount = physics_mod.CameraMount
  m = CameraMount(pitch_deg=pitch, yaw_deg=yaw, lateral_offset_m=offset)
  rp = float(resid_rpy[1])
  ry = float(resid_rpy[2])
  rr = float(resid_rpy[0])
  m.residual_pitch_rad = lambda t, rp=rp: rp
  m.residual_yaw_rad = lambda t, ry=ry: ry
  spec = scenarios_mod.ScenarioSpec(
    name=name,
    description=f"mount pitch {pitch:+.1f} yaw {yaw:+.1f} roll {roll:+.1f} offset {offset:+.2f}",
    duration_s=15.0,
    v_cruise_kph=100.0,
    road_fn=lambda: physics_mod.make_straight_road(1500.0),
    mount=m,
    max_lat_dev_pass_m=0.35,
  )
  # roll residual -> lateral bias h*tan(roll): inject as an uncompensated camera offset
  roll_bias = CAMERA_HEIGHT * math.tan(rr)
  orig_supported = stack.camera_offset_supported
  if abs(roll_bias) > 1e-9:
    # scenarios compute uncompensated_offset = 0 if camera_offset_supported else lateral_offset
    # fold roll bias into the mount offset and disable CameraOffset compensation only for the roll part
    m.lateral_offset_m = offset - roll_bias if not orig_supported else 0.0
    if orig_supported:
      # CameraOffset compensates 'offset' but not roll: emulate by shifting perceived d by roll bias
      m.lateral_offset_m = -roll_bias
      stack.camera_offset_supported = False
  try:
    res = scenarios_mod.run_scenario(spec, stack)
  finally:
    stack.camera_offset_supported = orig_supported
  return res


def evaluate_point(stack, scenarios_mod, physics_mod, has_env, pitch, yaw, roll, offset, calib_cache):
  key = (pitch, yaw, roll)
  if key not in calib_cache:
    calib_cache[key] = calibrate(pitch, yaw, roll)
  cal = calib_cache[key]
  pub = np.radians(cal["published_rpy_deg"])
  mount = np.array([math.radians(roll), math.radians(pitch), math.radians(yaw)])
  resid = mount - pub
  name = f"mount_p{pitch:+.0f}_y{yaw:+.0f}_r{roll:+.0f}_o{offset:+.2f}"
  res = run_closed_loop(stack, scenarios_mod, physics_mod, pitch, yaw, roll, offset, resid, name)
  warp_ok, path = warp_input_valid(has_env, pub, mount)
  status = res["status"]
  reasons = []
  if cal["status"] != "calibrated":
    reasons.append(f"calibration {cal['status']}")
  if not warp_ok:
    reasons.append("model input cropped")
  if status != "PASS":
    reasons.append(res["notes"])
  final = "PASS" if not reasons else "FAIL"
  return {
    "pitch": pitch, "yaw": yaw, "roll": roll, "offset": offset,
    "status": final,
    "lat_dev_max_m": res["lat_dev_max_m"],
    "lat_dev_rms_m": res["lat_dev_rms_m"],
    "lane_departures": res["lane_departures"],
    "calibration_status": cal["status"],
    "published_rpy_deg": [round(v, 2) for v in cal["published_rpy_deg"]],
    "residual_rpy_deg": [round(math.degrees(v), 2) for v in resid],
    "warp_path": path,
    "reasons": reasons,
  }


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("branch")
  ap.add_argument("--out", default=None)
  ap.add_argument("--repo", default=None, help="local checkout to test instead of fetching branch")
  ap.add_argument("--part", default="all", help="all | summary | grid:<start>:<stop> (pitch row indices)")
  args = ap.parse_args()

  wt = Path(args.repo) if args.repo else git_worktree(SIM_REPO, args.branch)
  # the target branch must win over anything inherited from PYTHONPATH / cwd
  wt_paths = {str(wt), str(wt / "opendbc_repo")}
  sys.path[:] = [str(wt), str(wt / "opendbc_repo")] + [p for p in sys.path if p not in wt_paths and Path(p or ".").resolve() != Path.cwd().resolve()]
  sys.path.append(str(SIM_REPO))
  install_host_stubs()
  import openpilot
  assert Path(openpilot.__file__).resolve().is_relative_to(wt.resolve()), openpilot.__file__

  from tools.heliora_sim import physics as physics_mod
  from tools.heliora_sim import scenarios as scenarios_mod
  from tools.heliora_sim.branch_hooks import load_branch_stack
  stack = load_branch_stack()
  has_env = (wt / "openpilot/selfdrive/locationd/mount_envelope.py").exists()

  cache: dict = {}
  out: dict = {"branch": args.branch, "extended_envelope": has_env, "camera_offset_supported": stack.camera_offset_supported}

  # named scenarios from the suite
  named = {}
  named_cases = [] if (args.part.startswith("grid:") or args.part in ("axes", "extras")) else [(15, -6, 0, 0, "mount_tilt_extreme"), (6, 3, 0, 0, "mount_tilt_in_range"), (0, 0, 0, 0.25, "mount_lateral_offset")]
  for pitch, yaw, roll, off, nm in named_cases:
    named[nm] = evaluate_point(stack, scenarios_mod, physics_mod, has_env, pitch, yaw, roll, off, cache)
  out["named"] = named

  # pitch/yaw grid
  pitches = list(range(-30, 27, 2))
  yaws = list(range(-24, 25, 2))
  grid = []
  rows = range(len(pitches))
  if args.part.startswith("grid:"):
    _, a, b = args.part.split(":")
    rows = range(int(a), min(int(b), len(pitches)))
  elif args.part != "all":
    rows = range(0)
  out["grid_rows"] = list(rows)
  for p in [pitches[i] for i in rows]:
    row = []
    for y in yaws:
      row.append(evaluate_point(stack, scenarios_mod, physics_mod, has_env, float(p), float(y), 0.0, 0.0, cache))
    grid.append(row)
  out["pitch_yaw_grid"] = {"pitches": pitches, "yaws": yaws,
                           "status": [[c["status"] for c in row] for row in grid],
                           "lat_dev_max": [[round(c["lat_dev_max_m"], 3) for c in row] for row in grid]}

  def axis_boundary(axis):
    """largest symmetric-ish passing range along one axis, others zero"""
    vals = np.arange(-32, 32.01, 1.0)
    passing = []
    for v in vals:
      kw = dict(pitch=0.0, yaw=0.0, roll=0.0, offset=0.0)
      kw[axis] = float(v)
      r = evaluate_point(stack, scenarios_mod, physics_mod, has_env, kw["pitch"], kw["yaw"], kw["roll"], kw["offset"], cache)
      if r["status"] == "PASS":
        passing.append(float(v))
    if not passing:
      return None
    # contiguous range containing 0
    lo = hi = 0.0
    s = set(passing)
    while (lo - 1.0) in s:
      lo -= 1.0
    while (hi + 1.0) in s:
      hi += 1.0
    return [lo, hi]

  if args.part in ("all", "summary", "axes"):
    out["axis_pass_range_deg"] = {a: axis_boundary(a) for a in ("pitch", "yaw", "roll")}

  if args.part in ("all", "summary", "extras"):
      # lateral offset sweep
    offs = []
    for o in np.arange(-0.50, 0.5001, 0.05):
      r = evaluate_point(stack, scenarios_mod, physics_mod, has_env, 0.0, 0.0, 0.0, float(round(o, 2)), cache)
      offs.append({"offset": round(float(o), 2), "status": r["status"], "lat_dev_max_m": r["lat_dev_max_m"]})
    out["lateral_offset_sweep"] = offs

    # roll sweep with pitch/yaw at the extreme case
    rolls = []
    for rr in range(-16, 17, 2):
      r = evaluate_point(stack, scenarios_mod, physics_mod, has_env, 15.0, -6.0, float(rr), 0.0, cache)
      rolls.append({"roll": rr, "status": r["status"], "lat_dev_max_m": r["lat_dev_max_m"], "reasons": r["reasons"]})
    out["roll_sweep_at_extreme"] = rolls

    # combined: extreme + lateral offset
    combos = []
    for p, y, r_, o in [(15, -6, 0, 0.25), (15, -6, 5, 0.25), (15, -6, -8, -0.25), (-12, 8, 5, 0.25), (18, 10, 0, 0),
                        (-20, -12, 0, 0), (20, 0, 0, 0), (0, 12, 0, 0), (0, 0, 10, 0), (10, 6, 6, -0.25)]:
      combos.append(evaluate_point(stack, scenarios_mod, physics_mod, has_env, float(p), float(y), float(r_), float(o), cache))
    out["combined"] = combos

    # convergence / bump
    conv = calibrate(15, -6, 0, seconds=60.0, bump={"t": 40.0, "dpitch": -6.0, "dyaw": 3.0})
    out["convergence_extreme_with_bump"] = conv
    conv2 = calibrate(6, 3, 0, seconds=60.0, bump={"t": 40.0, "dpitch": 4.0, "dyaw": -2.5})
    out["convergence_in_range_with_bump"] = conv2

  txt = json.dumps(out, indent=2)
  if args.out:
    Path(args.out).write_text(txt + chr(10))
  print(txt)


if __name__ == "__main__":
  main()
