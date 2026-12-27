"""Heliora TeslaCam ingestion CLI.

  python -m training.teslacam.cli scan    /path/to/TeslaCam [--manifest manifest.json]
  python -m training.teslacam.cli extract /path/to/clip-front.mp4 -o telemetry.csv
  python -m training.teslacam.cli build   /path/to/TeslaCam -o /path/to/out [--stride 3] [--no-sides]
  python -m training.teslacam.cli sync    telemetry.parquet comma_carstate.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from training.teslacam.ingest import group_into_sessions, scan_teslacam, write_manifest
from training.teslacam.samples import BuildOptions, build_session_samples
from training.teslacam.sei import SEI_COLUMNS, extract_sei_track
from training.teslacam.sync import align_teslacam_to_comma, load_comma_csv, load_comma_rlog
from training.teslacam.telemetry import clip_telemetry, write_table


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(prog="heliora-teslacam", description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)

  p = sub.add_parser("scan", help="scan and validate a TeslaCam folder")
  p.add_argument("root")
  p.add_argument("--manifest")
  p.add_argument("--no-sei", action="store_true")

  p = sub.add_parser("extract", help="extract SEI telemetry from one clip")
  p.add_argument("clip")
  p.add_argument("-o", "--output", required=True, help=".csv or .parquet")
  p.add_argument("--official-csv", action="store_true", help="emit rows exactly like Tesla's sei_extractor.py")

  p = sub.add_parser("build", help="build training samples for every session")
  p.add_argument("root")
  p.add_argument("-o", "--output", required=True)
  p.add_argument("--stride", type=int, default=1)
  p.add_argument("--no-sides", action="store_true")
  p.add_argument("--gps", choices=["auto", "always", "never"], default="auto")
  p.add_argument("--front-hfov", type=float, default=100.0)
  p.add_argument("--adjacent-labels", help="CSV: session_id,t_session,adjacent_left,adjacent_right")

  p = sub.add_parser("sync", help="align TeslaCam telemetry with a comma route")
  p.add_argument("telemetry")
  p.add_argument("comma", help="CSV (t, v_ego[, steeringAngleDeg]) or rlog/qlog")

  a = ap.parse_args(argv)
  if a.cmd == "scan":
    groups = scan_teslacam(a.root, check_sei=not a.no_sei)
    sessions = group_into_sessions(groups)
    for g in groups:
      cams = ",".join(sorted(g.clips))
      sei = sum(ci.n_sei for ci in g.clips.values())
      print(f"{g.group_id}: cameras=[{cams}] sei_frames={sei}" + (f" warnings={g.warnings}" if g.warnings else ""))
      for c, ci in g.clips.items():
        for e in ci.errors:
          print(f"   {c}: ERROR {e}")
    print(f"{len(groups)} minute groups, {sum(g.complete for g in groups)} complete, {len(sessions)} sessions")
    if a.manifest:
      write_manifest(groups, a.manifest)
  elif a.cmd == "extract":
    if a.official_csv:
      tr = extract_sei_track(a.clip)
      df = pd.DataFrame([m for m in tr.sei if m is not None], columns=SEI_COLUMNS)
      Path(a.output).write_text(df.to_csv(index=False))
    else:
      write_table(clip_telemetry(a.clip), a.output)
    print(f"wrote {a.output}")
  elif a.cmd == "build":
    groups = scan_teslacam(a.root)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    write_manifest(groups, out / "manifest.json")
    opts = BuildOptions(frame_stride=a.stride, include_side_frames=not a.no_sides, use_gps=a.gps,
                        front_hfov_deg=a.front_hfov, adjacent_labels=a.adjacent_labels)
    metas = []
    for sess in group_into_sessions(groups):
      if not any(g.has_front for g in sess):
        continue
      meta = build_session_samples(sess, out, opts)
      metas.append(meta)
      print(json.dumps(meta))
    (out / "sessions.json").write_text(json.dumps(metas, indent=2))
  elif a.cmd == "sync":
    tel = pd.read_parquet(a.telemetry) if a.telemetry.endswith(".parquet") else pd.read_csv(a.telemetry)
    comma = load_comma_csv(a.comma) if a.comma.endswith(".csv") else load_comma_rlog(a.comma)
    print(json.dumps(asdict(align_teslacam_to_comma(tel, comma)), indent=2))
  return 0


if __name__ == "__main__":
  sys.exit(main())
