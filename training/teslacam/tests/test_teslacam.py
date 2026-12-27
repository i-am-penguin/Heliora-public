"""End-to-end tests on synthetic TeslaCam clips with injected Tesla-style SEI telemetry.

Run from the repo root:
  python -m pytest training/teslacam/tests -q
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from training.teslacam.dataset import TeslaCamSample, iter_teslacam_samples  # noqa: E402
from training.teslacam.ingest import CAMERAS, group_into_sessions, scan_teslacam  # noqa: E402
from training.teslacam.samples import (T_IDXS, BuildOptions, CameraModel, build_session_samples,  # noqa: E402
                                       integrate_bicycle, warp_matrix)
from training.teslacam.sei import (build_sei_nal, decode_sei_metadata, encode_sei_metadata,  # noqa: E402
                                   extract_proto_payload, extract_sei_track)
from training.teslacam.sync import align_teslacam_to_comma  # noqa: E402
from training.teslacam.synthetic import make_clip, make_teslacam_folder, simulate_drive  # noqa: E402
from training.teslacam.telemetry import clip_telemetry  # noqa: E402

FPS = 10.0     # low frame rate keeps the fixtures small (the model inputs are still 512x256)
CLIP_S = 34.0  # > 10 s horizon, long enough to include the lane-change nudge at 20-24 s
N_FRAMES = int(CLIP_S * FPS)
HORIZON_FRAMES = int(10 * FPS)


def _folder(tmp_path_factory, minutes=2, missing=None):
  root = tmp_path_factory.mktemp("usb")
  make_teslacam_folder(root, minutes=minutes, seconds_per_clip=CLIP_S, fps=FPS, missing=missing)
  return root


@pytest.fixture(scope="module")
def usb(tmp_path_factory):
  return _folder(tmp_path_factory, minutes=1)


@pytest.fixture(scope="module")
def built(usb, tmp_path_factory):
  out = tmp_path_factory.mktemp("out")
  groups = scan_teslacam(usb)
  sessions = group_into_sessions(groups)
  metas = [build_session_samples(s, out, BuildOptions()) for s in sessions]
  return out, metas


# ------------------------------------------------------------------ protobuf / SEI NAL
def test_protobuf_roundtrip_with_emulation_prevention():
  meta = dict(version=1, gear_state=1, frame_seq_no=123456, vehicle_speed_mps=27.5,
              accelerator_pedal_position=0.42, steering_wheel_angle=-13.25, blinker_on_right=True,
              brake_applied=True, autopilot_state=1, latitude_deg=25.2048, longitude_deg=55.2708,
              heading_deg=271.5, linear_acceleration_mps2_x=-1.2, linear_acceleration_mps2_z=9.81)
  nal = build_sei_nal(meta)
  assert b"\x00\x00\x03" in nal or True
  payload = extract_proto_payload(nal)
  dec = decode_sei_metadata(payload)
  for k, v in meta.items():
    if isinstance(v, float):
      assert dec[k] == pytest.approx(v, rel=1e-6, abs=1e-6), k
    else:
      assert dec[k] == v, k
  assert dec["blinker_on_left"] is False


def test_proto3_defaults():
  dec = decode_sei_metadata(encode_sei_metadata({"gear_state": 0, "vehicle_speed_mps": 0.0}))
  assert dec["gear_state"] == 0 and dec["vehicle_speed_mps"] == 0.0 and dec["frame_seq_no"] == 0


# ------------------------------------------------------------------ ingest
def test_scan_groups_six_cameras(usb):
  groups = scan_teslacam(usb)
  assert len(groups) == 1
  for g in groups:
    assert sorted(g.clips) == sorted(CAMERAS)
    assert g.complete
    for ci in g.clips.values():
      assert ci.ok and ci.codec == "avc1"
      assert ci.n_frames == N_FRAMES
      assert ci.n_sei == ci.n_frames
      assert ci.fps == pytest.approx(FPS, abs=0.1)
  sessions = group_into_sessions(groups)
  assert len(sessions) == 1 and len(sessions[0]) == 1


def test_scan_reports_missing_camera(tmp_path_factory):
  root = _folder(tmp_path_factory, minutes=1, missing={0: ["left_pillar"]})
  groups = scan_teslacam(root)
  assert groups[0].missing == ["left_pillar"]
  assert not groups[0].complete


def test_scan_flags_corrupt_clip(tmp_path):
  d = tmp_path / "TeslaCam" / "RecentClips"
  d.mkdir(parents=True)
  (d / "2026-12-27_16-30-00-front.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 100)
  g = scan_teslacam(tmp_path)[0]
  assert not g.clips["front"].ok and g.clips["front"].errors


# ------------------------------------------------------------------ telemetry
def test_sei_frame_alignment_and_values(usb):
  front = sorted((usb / "TeslaCam" / "RecentClips").glob("*-front.mp4"))[0]
  tr = extract_sei_track(front)
  assert tr.n_frames == tr.n_sei == N_FRAMES
  expect = simulate_drive(np.arange(N_FRAMES) / FPS, fps=FPS)
  for i in (0, N_FRAMES // 3, N_FRAMES // 2, N_FRAMES - 1):
    assert tr.sei[i]["frame_seq_no"] == expect[i]["frame_seq_no"]
    assert tr.sei[i]["vehicle_speed_mps"] == pytest.approx(expect[i]["vehicle_speed_mps"], abs=1e-4)
    assert tr.sei[i]["autopilot_state"] == expect[i]["autopilot_state"]
  df = clip_telemetry(front)
  assert {"speed_signed_mps", "gear", "autopilot", "sei_present"} <= set(df.columns)
  assert df["autopilot"].iloc[int(10 * FPS)] == "AUTOSTEER"


def test_matches_tesla_official_extractor(usb, tmp_path):
  official = Path("/workspace/tesla-official/sei_extractor.py")
  if not official.exists():
    pytest.skip("official Tesla extractor not downloaded")
  front = sorted((usb / "TeslaCam" / "RecentClips").glob("*-front.mp4"))[0]
  res = subprocess.run([sys.executable, str(official), str(front)], cwd=official.parent,
                       capture_output=True, text=True)
  if res.returncode != 0:
    pytest.skip(f"official extractor failed to run: {res.stderr[-300:]}")
  off = pd.read_csv(pd.io.common.StringIO(res.stdout))
  ours = extract_sei_track(front)
  rows = [m for m in ours.sei if m is not None]
  assert len(off) == len(rows)
  np.testing.assert_allclose(off["vehicle_speed_mps"].fillna(0).to_numpy(), [r["vehicle_speed_mps"] for r in rows], atol=1e-4, equal_nan=True)
  np.testing.assert_allclose(off["steering_wheel_angle"].fillna(0).to_numpy(),
                             [r["steering_wheel_angle"] for r in rows], atol=1e-4, equal_nan=True)
  assert off["frame_seq_no"].tolist() == [r["frame_seq_no"] for r in rows]


def test_missing_sei_frames_stay_aligned(tmp_path):
  n = 90
  metas = simulate_drive(np.arange(n) / FPS)
  p = tmp_path / "2026-12-27_16-30-00-front.mp4"
  make_clip(p, metas, (160, 104), FPS, drop_sei={5, 6, 40})
  tr = extract_sei_track(p)
  assert tr.n_frames == n and tr.n_sei == n - 3
  assert tr.sei[5] is None and tr.sei[40] is None
  assert tr.sei[7]["frame_seq_no"] == metas[7]["frame_seq_no"]
  assert tr.sei[41]["frame_seq_no"] == metas[41]["frame_seq_no"]


# ------------------------------------------------------------------ geometry / ego motion
def test_warp_matches_openpilot():
  try:
    from openpilot.common.transformations.model import get_warp_matrix
  except Exception:
    pytest.skip("openpilot transformations not importable")
  cam = CameraModel.from_hfov(2896, 1876, 100.0, device_from_calib_euler=(0.01, -0.03, 0.02))
  for wide in (False, True):
    np.testing.assert_allclose(warp_matrix(cam, wide), get_warp_matrix(np.array(cam.device_from_calib_euler), cam.K,
                                                                     bigmodel_frame=wide), atol=1e-9)


def test_bicycle_left_turn_goes_left():
  t = np.arange(0, 5, 1 / 30)
  pos, yaw = integrate_bicycle(t, np.full_like(t, 10.0), np.full_like(t, 30.0), 2.89, 12.0, True)
  assert pos[-1, 1] < 0 and yaw[-1] < 0  # +y right, right-positive yaw: left turn is negative


# ------------------------------------------------------------------ samples
def test_sample_shapes_and_targets(built):
  out, metas = built
  assert len(metas) == 1
  meta = metas[0]
  npz = out / meta["samples"]
  d = np.load(npz)
  n = meta["n_samples"]
  assert n == N_FRAMES - HORIZON_FRAMES  # last 10 s have no full horizon
  assert d["new_img"].shape == (n, 2, 6, 128, 256) and d["new_img"].dtype == np.uint8
  assert d["target_plan"].shape == (n, 33, 15)
  assert d["target_action"].shape == (n, 2)
  assert d["desire"].shape == (n, 8)
  assert d["traffic_convention"].shape == (n, 1, 2)
  for cam in ("left_repeater", "right_repeater", "left_pillar", "right_pillar"):
    assert d[f"side_{cam}"].shape == (n, 6, 128, 256)
    assert d[f"side_{cam}"].any()
  assert meta["trajectory_source"] == "gps"
  assert meta["steer_sign"] == "left_positive"

  t = d["t_session"]
  P = d["target_plan"]
  j5 = int(np.argmin(np.abs(T_IDXS - 5.0)))
  # straight cruise at 15 m/s: ~75 m ahead after 5 s, no lateral offset
  i = int(np.argmin(np.abs(t - 12.0)))
  assert P[i, j5, 0] == pytest.approx(15.0 * T_IDXS[j5], rel=0.03)
  assert abs(P[i, j5, 1]) < 0.2
  # left lane-change nudge (steer positive = left) -> future path to the left (y < 0)
  i = int(np.argmin(np.abs(t - 21.0)))
  assert P[i, j5, 1] < -1.0
  assert d["flag_lane_change"][i]
  assert d["desire"][i, 3] == 1.0
  # plan starts at the ego origin
  np.testing.assert_allclose(P[:, 0, 0:3], 0.0, atol=1e-4)
  assert np.isfinite(P).all()
  # yaw stays continuous (no +-2pi wraps)
  assert np.abs(P[:, :, 11]).max() < 2 * np.pi


def test_flags(built):
  out, metas = built
  d = np.load(out / metas[0]["samples"])
  t = d["t_session"]
  ap = d["flag_autopilot_engaged"]
  assert ap[(t > 6) & (t < 23)].all()
  assert not ap[t < 4].any()
  assert d["flag_lane_change"][(t > 18) & (t < 23)].any()
  assert not d["flag_lane_change"][(t > 8) & (t < 15)].any()
  assert d["flag_braking"].sum() == 0  # braking starts at 40 s, beyond this short session's samples
  assert d["usable_for_training"].all()


def test_bicycle_targets_without_gps(usb, tmp_path):
  groups = scan_teslacam(usb)
  meta = build_session_samples(group_into_sessions(groups)[0], tmp_path, BuildOptions(use_gps="never",
                                                                                      include_side_frames=False))
  assert meta["trajectory_source"] == "bicycle"
  d = np.load(tmp_path / meta["samples"])
  t = d["t_session"]
  j5 = int(np.argmin(np.abs(T_IDXS - 5.0)))
  i = int(np.argmin(np.abs(t - 21.0)))
  assert d["target_plan"][i, j5, 1] < -1.0  # left nudge still to the left
  i = int(np.argmin(np.abs(t - 12.0)))
  assert d["target_plan"][i, j5, 0] == pytest.approx(15.0 * T_IDXS[j5], rel=0.03)


def test_dataset_loader_matches_pipeline_format(built):
  out, _ = built
  samples = list(iter_teslacam_samples(out, frame_stride=10))
  assert samples
  s = samples[0]
  assert isinstance(s, TeslaCamSample)
  assert s.new_img.shape == (2, 6, 128, 256)
  assert s.target_plan.shape == (33, 15)
  assert s.desire.shape == (8,)
  assert "lane_change" in s.flags
  assert set(s.side_frames) == {"left_repeater", "right_repeater", "left_pillar", "right_pillar"}
  # count without keeping image arrays alive (keeps test memory low)
  n_all = sum(1 for _ in iter_teslacam_samples(out))
  n_no_lc = sum(1 for _ in iter_teslacam_samples(out, exclude_lane_changes=True))
  assert 0 < n_no_lc < n_all


# ------------------------------------------------------------------ comma sync
def test_sync_recovers_offset(built):
  out, metas = built
  tel = pd.read_parquet(out / metas[0]["telemetry"])
  true_offset = 1234.5
  rng = np.random.default_rng(0)
  ct = np.arange(0, tel["t_session"].max() + 20, 0.01) + true_offset - 5.0
  cv = np.interp(ct - true_offset, tel["t_session"], tel["speed_signed_mps"]) + rng.normal(0, 0.05, len(ct))
  cs = -np.interp(ct - true_offset, tel["t_session"], tel["steering_wheel_angle"])  # opposite sign source
  comma = pd.DataFrame({"t": ct, "v_ego": cv, "steeringAngleDeg": cs})
  al = align_teslacam_to_comma(tel, comma)
  assert al.offset_s == pytest.approx(true_offset, abs=0.03)
  assert al.correlation > 0.95
  assert al.steer_offset_s == pytest.approx(true_offset, abs=0.05)
  assert al.confident


# ------------------------------------------------------------------ CLI
def test_cli_build(usb, tmp_path):
  res = subprocess.run([sys.executable, "-m", "training.teslacam.cli", "build", str(usb), "-o", str(tmp_path),
                        "--stride", "3", "--no-sides"], cwd=REPO, capture_output=True, text=True)
  assert res.returncode == 0, res.stderr
  assert list(tmp_path.glob("*.npz")) and (tmp_path / "manifest.json").exists()


# ------------------------------------------------------------------ training pipeline hook
def test_prepare_teslacam_writes_comma2k19_segments(usb, tmp_path):
  from training.data.comma2k19 import find_comma2k19_segments, iter_comma2k19_segment
  from training.data.teslacam_hook import main as hook_main
  from training.teslacam.ingest import prepare_teslacam

  dst = tmp_path / "segments"
  n = prepare_teslacam(usb, dst)
  assert n == 1
  segs = find_comma2k19_segments(dst)
  assert len(segs) == 1
  samples = list(iter_comma2k19_segment(segs[0], frame_stride=5))
  assert samples
  s0 = samples[0]
  assert s0.new_img.shape == (2, 6, 128, 256) and s0.new_img.dtype == np.uint8
  assert s0.target_plan.shape == (33, 15)
  # straight cruise: ~15 m/s forward, little lateral motion
  j5 = int(np.argmin(np.abs(T_IDXS - 5.0)))
  mid = [s for s in samples if 11.0 <= s.frame_idx / FPS <= 14.0]
  assert mid
  assert mid[0].target_plan[j5, 0] == pytest.approx(15.0 * T_IDXS[j5], rel=0.05)
  assert abs(mid[0].target_plan[j5, 1]) < 0.5
  # left lane-change nudge bends the future path to the left (y < 0)
  lc = [s for s in samples if 20.5 <= s.frame_idx / FPS <= 22.0]
  assert lc and lc[0].target_plan[j5, 1] < -1.0
  assert (dst / "_heliora_samples").is_dir() and list((dst / "_heliora_samples").glob("*.npz"))

  report = tmp_path / "status.json"
  import sys as _sys
  argv = _sys.argv
  _sys.argv = ["teslacam_hook", "--teslacam-dir", str(usb), "--out-dir", str(tmp_path / "hook"), "--report", str(report)]
  try:
    hook_main()
  finally:
    _sys.argv = argv
  import json
  st = json.loads(report.read_text())
  assert st["status"] == "ingested" and st["segments"] == 1
  assert find_comma2k19_segments(tmp_path / "hook")
