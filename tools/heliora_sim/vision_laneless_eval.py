#!/usr/bin/env python3
"""Vision-level laneless evaluation of the stock driving model on real frames.

Runs driving_supercombo.onnx on CPU (onnxruntime). comma2k19 frames are compared
against GNSS/odometry future trajectory. Public stills (BDD100K) have no future
pose, so path error is measured against the model's own clear-frame path, and
road departure uses the model's predicted road edges.

Paired degradations: lane-paint fade/erase at 30/60/90/100%, sand overlay, night gamma.
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
  sys.path.insert(0, str(REPO))

from openpilot.selfdrive.heliora.night_path import NightPathStabilizer, is_night_frame
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.helpers import load_model
from openpilot.selfdrive.modeld.parse_model_outputs import Parser

MODEL_W, MODEL_H = 512, 256
EVAL_DISTS_M = (10.0, 20.0, 40.0)
HALF_CAR_M = 0.99
CONDITIONS = (
  "clear",
  "fade_30",
  "fade_60",
  "fade_90",
  "erase_100",
  "sand",
  "night",
)
ACTIVE_CONDITIONS = CONDITIONS


def rgb_to_6ch(rgb: np.ndarray) -> np.ndarray:
  img = Image.fromarray(rgb).resize((MODEL_W, MODEL_H), Image.BILINEAR)
  yuv = np.asarray(img.convert("YCbCr"), dtype=np.uint8)
  y = yuv[:, :, 0]
  u = yuv[0::2, 0::2, 1]
  v = yuv[0::2, 0::2, 2]
  out = np.empty((6, 128, 256), dtype=np.uint8)
  out[0] = y[0::2, 0::2]
  out[1] = y[1::2, 0::2]
  out[2] = y[0::2, 1::2]
  out[3] = y[1::2, 1::2]
  out[4] = u
  out[5] = v
  return out


def decode_hevc_rgb(video_path: Path, max_frames: int | None = None) -> np.ndarray:
  cmd = [
    "ffmpeg", "-v", "error", "-i", str(video_path),
    "-vf", f"scale={MODEL_W}:{MODEL_H}",
    "-pix_fmt", "rgb24", "-f", "rawvideo",
  ]
  if max_frames is not None:
    cmd += ["-frames:v", str(max_frames)]
  cmd.append("-")
  proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
  frame_bytes = MODEL_W * MODEL_H * 3
  n = len(proc.stdout) // frame_bytes
  buf = np.frombuffer(proc.stdout[: n * frame_bytes], dtype=np.uint8)
  return buf.reshape(n, MODEL_H, MODEL_W, 3)


def _road_colour(rgb: np.ndarray) -> np.ndarray:
  h = rgb.shape[0]
  roi = rgb[int(h * 0.55) :, :, :]
  return np.median(roi.reshape(-1, 3), axis=0).astype(np.float32)


def degrade_rgb(rgb: np.ndarray, condition: str) -> np.ndarray:
  if condition == "clear":
    return rgb
  img = rgb.astype(np.float32)
  h, w = img.shape[:2]
  road = _road_colour(rgb)
  lower = np.zeros((h, w), dtype=bool)
  lower[int(h * 0.48) :, :] = True
  # After 512x256 resize, California / BDD paint is only modestly brighter than
  # asphalt. Use local contrast against the road median, plus a yellow cue.
  gray = img.mean(axis=2)
  road_med = float(np.median(gray[int(h * 0.55) :]))
  contrast = gray > (road_med + 12.0)
  yellow = (img[:, :, 0] > 110) & (img[:, :, 1] > 95) & (img[:, :, 2] < 100) & (gray > road_med + 6.0)
  paint = lower & (contrast | yellow)

  fade = {"fade_30": 0.30, "fade_60": 0.60, "fade_90": 0.90, "erase_100": 1.00}.get(condition)
  if fade is not None:
    img[paint] = img[paint] * (1.0 - fade) + road * fade
  elif condition == "sand":
    sand = np.array([175.0, 158.0, 132.0], dtype=np.float32)
    img[int(h * 0.50) :] = img[int(h * 0.50) :] * 0.55 + sand * 0.45
    img[paint] = sand
  elif condition == "night":
    img = 255.0 * np.power(np.clip(img / 255.0, 0.0, 1.0), 2.4) * 0.28
  return np.clip(img, 0, 255).astype(np.uint8)


def quat_wxyz_to_rot(q: np.ndarray) -> Rotation:
  q_xyzw = np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)
  return Rotation.from_quat(q_xyzw)


def gt_lateral_at_distances(positions, orientations, times, frame_idx: int) -> dict[float, float] | None:
  t0 = float(times[frame_idx])
  if times[-1] - t0 < 4.0:
    return None
  p0 = positions[frame_idx]
  r0_inv = quat_wxyz_to_rot(orientations[frame_idx]).inv()
  # Sample a dense future window and interpolate y at target x.
  horizon = min(times[-1], t0 + 6.0)
  ts = np.linspace(t0, horizon, 80)
  p_fut = np.stack([np.interp(ts, times, positions[:, c]) for c in range(3)], axis=-1)
  local = r0_inv.apply(p_fut - p0)
  xs, ys = local[:, 0], local[:, 1]
  # Keep forward motion only.
  order = np.argsort(xs)
  xs, ys = xs[order], ys[order]
  out = {}
  for d in EVAL_DISTS_M:
    if xs[-1] < d or xs[0] > d:
      return None
    out[d] = float(np.interp(d, xs, ys))
  return out


def stabilize_night_plan(parsed: dict, rgb: np.ndarray, stab: NightPathStabilizer) -> np.ndarray:
  plan = np.array(parsed["plan"][0], copy=True)
  night = is_night_frame(rgb)
  lead_y = None
  lead_prob = 0.0
  if "lead" in parsed and "lead_prob" in parsed:
    lead_prob = float(parsed["lead_prob"][0][0])
    lead_y = float(np.array(parsed["lead"][0])[0, 0, 1])
  edges = parsed["road_edges"][0]
  plan[:, 1] = stab.stabilize_plan(
    plan[:, 0], plan[:, 1],
    night=night,
    road_left_y=edges[0, :, 0],
    road_right_y=edges[1, :, 0],
    lead_y=lead_y,
    lead_prob=lead_prob,
  )
  return plan


def path_lateral_at_distances(plan: np.ndarray) -> dict[float, float] | None:
  xs = plan[:, 0]
  ys = plan[:, 1]
  if xs[-1] < 40.0:
    # Low-speed / short plan: still report whatever distance is reached.
    pass
  out = {}
  for d in EVAL_DISTS_M:
    if xs.max() < d:
      out[d] = float(ys[-1])
    else:
      out[d] = float(np.interp(d, xs, ys))
  return out


def path_leaves_road(plan: np.ndarray, road_edges: np.ndarray) -> bool:
  xs = plan[:, 0]
  ys = plan[:, 1]
  # road_edges: [2, 33, 2] -> y channel index 0? parse is (NUM, IDX, WIDTH=2) typically x,y or y?
  # ModelConstants.LANE_LINES_WIDTH = 2. fill uses net y as [..., 0] in fill_model_msg for lane y.
  # Check fill_model_msg: fill_xyzt(..., net_output_data['road_edges'][0,i,:,0], ...)
  left_y = road_edges[0, :, 0]
  right_y = road_edges[1, :, 0]
  n = min(len(xs), len(left_y), 20)
  for i in range(n):
    if xs[i] < 5.0 or xs[i] > 40.0:
      continue
    lo = min(left_y[i], right_y[i]) + HALF_CAR_M
    hi = max(left_y[i], right_y[i]) - HALF_CAR_M
    if ys[i] < lo or ys[i] > hi:
      return True
  return False


class DrivingOnnx:
  def __init__(self, onnx_path: Path):
    import onnxruntime as ort
    self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    jits = load_model("driving")
    import base64
    self.slices = pickle.loads(base64.b64decode(jits["metadata"]["metadata"]["output_slices"]))
    self.parser = Parser()
    self.reset()

  def reset(self) -> None:
    self.state_img = np.zeros((2, 5, 6, 128, 256), np.uint8)
    self.state_desire = np.zeros((132, 1, 8), np.float32)
    self.state_feat = np.zeros((128, 1, 512), np.float32)
    self.prev = np.zeros((6, 128, 256), np.uint8)

  def step(self, frame_6ch: np.ndarray) -> dict[str, np.ndarray]:
    new_img = np.stack([self.prev, frame_6ch], axis=0)
    feeds = {
      "new_img": new_img,
      "desire": np.zeros((8,), np.float32),
      "traffic_convention": np.array([[1.0, 0.0]], np.float32),
      "action_t": np.array([[0.2, 0.2]], np.float32),
      "state_img_q": self.state_img,
      "state_desire_q": self.state_desire,
      "state_feat_q": self.state_feat,
    }
    outs = self.sess.run(None, feeds)
    raw, next_img, next_desire, next_feat = outs
    self.state_img = next_img
    self.state_desire = next_desire
    self.state_feat = next_feat
    self.prev = frame_6ch
    sliced = {k: raw[0, v][np.newaxis, ...] for k, v in self.slices.items()}
    return self.parser.parse_outputs(sliced)


def summarize(rows: list[dict]) -> dict:
  by = {}
  for r in rows:
    by.setdefault(r["condition"], []).append(r)
  clear = by.get("clear", [])
  clear_err = {d: float(np.mean([c["err_m"][str(d)] for c in clear])) if clear else 0.0 for d in EVAL_DISTS_M}
  summary = {}
  for cond, items in by.items():
    mean_err = {d: float(np.mean([it["err_m"][str(d)] for it in items])) for d in EVAL_DISTS_M}
    ratios = {}
    for d in EVAL_DISTS_M:
      # Absolute metres are the primary number. Ratio uses a 5 cm floor so a
      # self-compared still (clear error = 0) does not explode.
      base = max(clear_err[d], 0.05)
      ratios[str(d)] = mean_err[d] / base
    summary[cond] = {
      "n": len(items),
      "mean_err_m": {str(d): round(mean_err[d], 4) for d in EVAL_DISTS_M},
      "ratio_vs_clear": {str(d): round(ratios[str(d)], 3) for d in EVAL_DISTS_M},
      "road_departure_rate": round(float(np.mean([it["left_road"] for it in items])), 4),
      "gt_available": bool(items and items[0].get("gt")),
    }
  return {"clear_mean_err_m": {str(d): round(clear_err[d], 4) for d in EVAL_DISTS_M}, "by_condition": summary}


def eval_comma2k19(model: DrivingOnnx, seg_dir: Path, stride: int, max_frames: int) -> list[dict]:
  frames = decode_hevc_rgb(seg_dir / "video.hevc", max_frames=max_frames)
  gp = seg_dir / "global_pose"
  positions = np.load(gp / "frame_positions")
  orientations = np.load(gp / "frame_orientations")
  times = np.load(gp / "frame_times")
  n = min(len(frames), len(times), len(positions), len(orientations))
  rows = []
  # Precompute clear predictions so degraded runs can also be scored vs GT.
  for cond in ACTIVE_CONDITIONS:
    model.reset()
    stab = NightPathStabilizer()
    for i in range(n):
      rgb = degrade_rgb(frames[i], cond)
      parsed = model.step(rgb_to_6ch(rgb))
      plan = stabilize_night_plan(parsed, rgb, stab) if cond == "night" else parsed["plan"][0]
      if i < 8 or (i % stride) != 0:
        continue
      gt = gt_lateral_at_distances(positions, orientations, times, i)
      if gt is None:
        continue
      pred = path_lateral_at_distances(plan)
      # Align sign: comma local y may be opposite of model y. Choose the sign
      # that matches clear-frame correlation later; store both raw values.
      err = {str(d): abs(pred[d] - gt[d]) for d in EVAL_DISTS_M}
      err_flip = {str(d): abs(pred[d] + gt[d]) for d in EVAL_DISTS_M}
      rows.append({
        "source": "comma2k19",
        "clip": seg_dir.name,
        "frame": i,
        "condition": cond,
        "pred_y": {str(d): pred[d] for d in EVAL_DISTS_M},
        "gt_y": {str(d): gt[d] for d in EVAL_DISTS_M},
        "err_m": err,
        "err_flip_m": err_flip,
        "left_road": bool(path_leaves_road(plan, parsed["road_edges"][0])),
        "gt": True,
        "lane_prob_mean": float(np.mean(parsed["lane_lines_prob"][0])),
      })
  # Pick the GT sign that minimises clear-frame error.
  clear = [r for r in rows if r["condition"] == "clear"]
  if clear:
    e = np.mean([r["err_m"]["20.0"] for r in clear])
    ef = np.mean([r["err_flip_m"]["20.0"] for r in clear])
    use_flip = ef < e
    for r in rows:
      if use_flip:
        r["err_m"] = r["err_flip_m"]
        r["gt_y"] = {k: -v for k, v in r["gt_y"].items()}
      r["gt_sign_flipped"] = bool(use_flip)
  return rows


def eval_stills(model: DrivingOnnx, image_paths: list[Path]) -> list[dict]:
  rows = []
  for path in image_paths:
    rgb0 = np.asarray(Image.open(path).convert("RGB"))
    clear_pred = None
    for cond in ACTIVE_CONDITIONS:
      model.reset()
      stab = NightPathStabilizer()
      rgb = degrade_rgb(rgb0, cond)
      parsed = None
      # Warm temporal state with the same still.
      for _ in range(6):
        parsed = model.step(rgb_to_6ch(rgb))
      plan = stabilize_night_plan(parsed, rgb, stab) if cond == "night" else parsed["plan"][0]
      pred = path_lateral_at_distances(plan)
      if cond == "clear":
        clear_pred = pred
      err = {str(d): abs(pred[d] - clear_pred[d]) for d in EVAL_DISTS_M}
      rows.append({
        "source": "bdd100k",
        "clip": path.name,
        "frame": 0,
        "condition": cond,
        "pred_y": {str(d): pred[d] for d in EVAL_DISTS_M},
        "err_m": err,
        "left_road": bool(path_leaves_road(plan, parsed["road_edges"][0])),
        "gt": False,
        "lane_prob_mean": float(np.mean(parsed["lane_lines_prob"][0])),
      })
  return rows


def find_comma_segment(root: Path) -> Path | None:
  for vid in sorted(root.rglob("video.hevc")):
    if (vid.parent / "global_pose" / "frame_positions").exists():
      return vid.parent
  return None


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--comma-root", type=Path, default=Path("/tmp/heliora-vision-data/comma2k19"))
  ap.add_argument("--bdd-root", type=Path, default=Path("/tmp/heliora-vision-data/bdd"))
  ap.add_argument("--stride", type=int, default=10)
  ap.add_argument("--max-frames", type=int, default=1000)
  ap.add_argument("--out", type=Path, default=REPO / "sim_reports" / "vision_laneless_report.json")
  ap.add_argument("--conditions", default="", help="Comma-separated subset of CONDITIONS")
  args = ap.parse_args()
  global ACTIVE_CONDITIONS
  if args.conditions.strip():
    ACTIVE_CONDITIONS = tuple(c.strip() for c in args.conditions.split(",") if c.strip())

  t0 = time.perf_counter()
  model = DrivingOnnx(REPO / "openpilot/selfdrive/modeld/models/driving_supercombo.onnx")
  rows: list[dict] = []
  notes = []

  seg = find_comma_segment(args.comma_root)
  if seg is None:
    notes.append(f"comma2k19 segment not found under {args.comma_root}")
  else:
    rows.extend(eval_comma2k19(model, seg, args.stride, args.max_frames))

  stills = sorted(args.bdd_root.glob("*.jpg")) if args.bdd_root.exists() else []
  if not stills:
    notes.append(f"no BDD100K stills under {args.bdd_root}")
  else:
    rows.extend(eval_stills(model, stills))

  comma_rows = [r for r in rows if r["source"] == "comma2k19"]
  bdd_rows = [r for r in rows if r["source"] == "bdd100k"]
  report = {
    "meta": {
      "model": "driving_supercombo.onnx",
      "runtime": "onnxruntime CPU",
      "runtime_s": round(time.perf_counter() - t0, 2),
      "comma_segment": str(seg) if seg else None,
      "bdd_stills": len(stills),
      "notes": notes + [
        "Mapillary Vistas requires a login; no frames were available on this VM.",
        "OpenDV-YouTube clips were not downloaded (YouTube ToS / no local clips).",
        "DrivingDojo was not present locally and was not downloaded.",
        "BDD100K stills have no future GNSS; error is vs the model's own clear-frame path.",
      ],
    },
    "comma2k19": summarize(comma_rows) if comma_rows else {},
    "bdd100k": summarize(bdd_rows) if bdd_rows else {},
    "n_rows": len(rows),
  }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(report, indent=2) + "\n")
  print(json.dumps(report, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
