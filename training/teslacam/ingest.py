"""Scan a TeslaCam USB folder, group the per-camera clips of each minute, validate them.

Tesla writes one MP4 per camera per minute:
  TeslaCam/RecentClips/2026-12-27_16-30-00-front.mp4
  TeslaCam/RecentClips/2026-12-27_16-30-00-left_repeater.mp4 ...
  TeslaCam/SavedClips/<event>/..., TeslaCam/SentryClips/<event>/...
HW4 clip sizes: front 2896x1876, the other five 1448x938, all ~30 fps (verified against
public HW4 samples, e.g. https://teslanorth.com/2023/03/06/first-look-tesla-hw4-dashcam-clips-recorded-during-day-and-night-videos/).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from training.teslacam.sei import extract_sei_track, read_track_info

CAMERAS = ("front", "back", "left_repeater", "right_repeater", "left_pillar", "right_pillar")
SIDE_CAMERAS = ("left_repeater", "right_repeater", "left_pillar", "right_pillar")
CLIP_FOLDERS = ("RecentClips", "SavedClips", "SentryClips", "TrackModeClips")
HW4_SIZES = {"front": (2896, 1876)}
HW4_SIDE_SIZE = (1448, 938)
HW3_SIZE = (1280, 960)

NAME_RE = re.compile(
  r"^(?P<ts>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})-(?P<cam>front|back|left_repeater|right_repeater|left_pillar|right_pillar)\.mp4$",
  re.IGNORECASE)


@dataclass
class ClipInfo:
  path: str
  camera: str
  ok: bool = True
  codec: str = ""
  width: int = 0
  height: int = 0
  fps: float = 0.0
  n_frames: int = 0
  duration_s: float = 0.0
  n_sei: int = 0
  hardware: str = "unknown"
  warnings: list[str] = field(default_factory=list)
  errors: list[str] = field(default_factory=list)


@dataclass
class ClipGroup:
  group_id: str                 # e.g. RecentClips/2026-12-27_16-30-00
  folder: str                   # RecentClips / SavedClips/<event> / ...
  timestamp: str                # YYYY-MM-DD_HH-MM-SS (car local time)
  clips: dict[str, ClipInfo] = field(default_factory=dict)
  missing: list[str] = field(default_factory=list)
  warnings: list[str] = field(default_factory=list)

  @property
  def start_time(self) -> datetime:
    return datetime.strptime(self.timestamp, "%Y-%m-%d_%H-%M-%S")

  @property
  def complete(self) -> bool:
    return not self.missing

  @property
  def has_front(self) -> bool:
    return "front" in self.clips and self.clips["front"].ok


def _hardware_from_size(camera: str, w: int, h: int) -> str:
  if (w, h) == HW4_SIZES.get(camera, HW4_SIDE_SIZE):
    return "HW4"
  if (w, h) == HW3_SIZE:
    return "HW3"
  return "unknown"


def probe_clip(path: Path, camera: str, check_sei: bool = True) -> ClipInfo:
  ci = ClipInfo(path=str(path), camera=camera)
  try:
    ti = read_track_info(path)
  except Exception as e:  # truncated / corrupt file
    ci.ok = False
    ci.errors.append(f"unreadable mp4: {e}")
    return ci
  ci.codec, ci.width, ci.height = ti.codec, ti.width, ti.height
  ci.n_frames = len(ti.sample_sizes)
  ci.hardware = _hardware_from_size(camera, ti.width, ti.height)
  if ti.fragmented:
    ci.warnings.append("fragmented MP4")
  if ci.n_frames == 0 or not ti.sample_offsets:
    ci.ok = False
    ci.errors.append("no video samples")
    return ci
  if ti.timescale and ti.sample_pts:
    span = (max(ti.sample_pts) - min(ti.sample_pts)) / ti.timescale
    ci.duration_s = span + (span / max(1, ci.n_frames - 1) if ci.n_frames > 1 else 0)
    ci.fps = (ci.n_frames - 1) / span if span > 0 and ci.n_frames > 1 else 0.0
  if ci.hardware == "unknown":
    ci.warnings.append(f"unexpected resolution {ci.width}x{ci.height}")
  if ci.fps and not (20.0 <= ci.fps <= 40.0):
    ci.warnings.append(f"unexpected frame rate {ci.fps:.2f}")
  if check_sei:
    try:
      tr = extract_sei_track(path)
      ci.n_sei = tr.n_sei
      if tr.n_frames and tr.n_frames != ci.n_frames:
        ci.warnings.append(f"parsed {tr.n_frames} frames but sample table has {ci.n_frames}")
      if tr.n_sei == 0:
        ci.warnings.append("no SEI telemetry (firmware < 2025.44.25, parked/sentry, or stripped)")
      elif tr.n_sei < 0.9 * tr.n_frames:
        ci.warnings.append(f"SEI present on only {tr.n_sei}/{tr.n_frames} frames")
    except Exception as e:
      ci.warnings.append(f"SEI parse failed: {e}")
  return ci


def find_teslacam_root(root: Path) -> Path:
  root = Path(root)
  if (root / "TeslaCam").is_dir():
    return root / "TeslaCam"
  return root


def scan_teslacam(root: str | Path, check_sei: bool = True) -> list[ClipGroup]:
  """Return clip groups (one per minute per folder), sorted by folder then time."""
  base = find_teslacam_root(Path(root))
  groups: dict[tuple[str, str], ClipGroup] = {}
  for p in sorted(base.rglob("*.mp4")):
    m = NAME_RE.match(p.name)
    if not m:
      continue
    rel_dir = p.parent.relative_to(base).as_posix()
    ts = m.group("ts")
    cam = m.group("cam").lower()
    key = (rel_dir, ts)
    if key not in groups:
      folder_tag = rel_dir if rel_dir != "." else ""
      gid = f"{folder_tag}/{ts}" if folder_tag else ts
      groups[key] = ClipGroup(group_id=gid, folder=folder_tag, timestamp=ts)
    g = groups[key]
    if cam in g.clips:
      g.warnings.append(f"duplicate {cam} clip: {p}")
      continue
    g.clips[cam] = probe_clip(p, cam, check_sei=check_sei)
  out = []
  for key in sorted(groups):
    g = groups[key]
    g.missing = [c for c in CAMERAS if c not in g.clips]
    if g.missing:
      g.warnings.append("missing cameras: " + ", ".join(g.missing))
    counts = {c: ci.n_frames for c, ci in g.clips.items() if ci.ok}
    if counts and max(counts.values()) - min(counts.values()) > 2:
      g.warnings.append(f"camera frame counts differ: {counts}")
    out.append(g)
  return out


def group_into_sessions(groups: list[ClipGroup], max_gap_s: float = 90.0) -> list[list[ClipGroup]]:
  """Chain consecutive minute groups of the same folder into continuous sessions."""
  sessions: list[list[ClipGroup]] = []
  for g in sorted(groups, key=lambda g: (g.folder, g.timestamp)):
    if sessions:
      prev = sessions[-1][-1]
      gap = (g.start_time - prev.start_time).total_seconds()
      if prev.folder == g.folder and 0 < gap <= max_gap_s:
        sessions[-1].append(g)
        continue
    sessions.append([g])
  return sessions


def manifest(groups: list[ClipGroup]) -> dict:
  return {
    "n_groups": len(groups),
    "n_complete": sum(g.complete for g in groups),
    "groups": [
      {**{k: v for k, v in asdict(g).items() if k != "clips"},
       "clips": {c: asdict(ci) for c, ci in g.clips.items()}}
      for g in groups
    ],
  }


def write_manifest(groups: list[ClipGroup], path: str | Path) -> None:
  Path(path).write_text(json.dumps(manifest(groups), indent=2))


def prepare_teslacam(src, dst) -> int:
  """Hook entry point used by training/data/teslacam_hook.py. See training/teslacam/prepare.py."""
  from training.teslacam.prepare import prepare_teslacam as _prepare
  return _prepare(src, dst)
