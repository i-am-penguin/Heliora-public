#!/usr/bin/env python3
"""TeslaCam ingestion hook for Heliora training.

TODO(training/teslacam): when the training/teslacam branch lands, it should provide
  training/teslacam/ingest.py exposing
      prepare_teslacam(src: Path, dst: Path) -> int
  which converts a Tesla USB "TeslaCam" folder (RecentClips/SavedClips/SentryClips,
  *-front.mp4 etc.) into comma2k19-style segment folders:
      <dst>/<clip>/<n>/video.hevc
      <dst>/<clip>/<n>/global_pose/{frame_positions,frame_orientations,frame_velocities,frame_times}
  (poses estimated from visual odometry / GPS if available, since TeslaCam clips carry
  no pose log). Until then this hook only inventories the footage and reports status.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

VIDEO_EXTS = {".mp4", ".hevc", ".h265", ".mkv"}


def inventory(src: Path) -> dict:
  files = [p for p in src.rglob("*") if p.suffix.lower() in VIDEO_EXTS]
  front = [p for p in files if "front" in p.name.lower()]
  return {
    "source": str(src),
    "videos": len(files),
    "front_camera_videos": len(front),
    "bytes": int(sum(p.stat().st_size for p in files)),
  }


def main() -> None:
  ap = argparse.ArgumentParser(description="TeslaCam ingestion hook (activates when training/teslacam lands).")
  ap.add_argument("--teslacam-dir", type=Path, required=True, help="TODO path param: TeslaCam footage folder")
  ap.add_argument("--out-dir", type=Path, required=True)
  ap.add_argument("--report", type=Path, default=None)
  args = ap.parse_args()

  status: dict = {"teslacam_dir": str(args.teslacam_dir)}
  if not args.teslacam_dir.exists():
    status["status"] = "missing"
    status["message"] = f"TeslaCam folder not found: {args.teslacam_dir}"
  else:
    status.update(inventory(args.teslacam_dir))
    try:
      mod = importlib.import_module("training.teslacam.ingest")
    except ImportError:
      mod = None
    if mod is None or not hasattr(mod, "prepare_teslacam"):
      status["status"] = "pending_training_teslacam"
      status["message"] = ("training/teslacam has not landed yet; footage inventoried but not used. "
                           "It will be ingested automatically on the next run once training/teslacam is merged.")
    else:
      n = mod.prepare_teslacam(args.teslacam_dir, args.out_dir)
      status["status"] = "ingested"
      status["segments"] = int(n)
      status["out_dir"] = str(args.out_dir)
  print(json.dumps(status, indent=2))
  if args.report:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
  main()
