#!/usr/bin/env python3
"""Download and extract MIT-licensed comma2k19 chunks from Hugging Face.

Each raw_data/Chunk_N.zip is ~8–10 GB. The zip is deleted after a successful
extract so peak disk stays near one extra chunk.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from training.data.hf_auth import hf_token


def free_gb(path: Path) -> float:
  usage = shutil.disk_usage(path)
  return usage.free / (1024 ** 3)


def download_chunk(chunk: int, dest_root: Path, dl_root: Path, min_free_gb: float) -> Path:
  dest_root.mkdir(parents=True, exist_ok=True)
  dl_root.mkdir(parents=True, exist_ok=True)
  marker = dest_root / f".chunk_{chunk}.extracted"
  if marker.exists():
    print(f"[download] chunk {chunk} already extracted")
    return dest_root

  avail = free_gb(dest_root)
  if avail < min_free_gb:
    raise RuntimeError(f"need >= {min_free_gb:.0f} GB free for chunk {chunk}, have {avail:.1f} GB")

  print(f"[download] fetching raw_data/Chunk_{chunk}.zip ({avail:.1f} GB free)", flush=True)
  zip_path = Path(hf_hub_download(
    repo_id="commaai/comma2k19",
    filename=f"raw_data/Chunk_{chunk}.zip",
    repo_type="dataset",
    local_dir=str(dl_root),
    token=hf_token(),
  ))
  print(f"[download] extracting {zip_path} -> {dest_root}", flush=True)
  subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(dest_root)], check=True)
  zip_path.unlink(missing_ok=True)
  marker.write_text("ok\n")
  n_vid = len(list(dest_root.rglob("video.hevc")))
  print(f"[download] chunk {chunk} ready; segments so far: {n_vid}", flush=True)
  return dest_root


def main() -> None:
  ap = argparse.ArgumentParser(description="Download comma2k19 MIT chunks.")
  ap.add_argument("--dest", type=Path, default=Path("/home/ubuntu/heliora-data/comma2k19"))
  ap.add_argument("--dl-dir", type=Path, default=Path("/home/ubuntu/heliora-data/dl"))
  ap.add_argument("--chunks", type=str, default="all", help="all | N | comma list, e.g. 1,2,3")
  ap.add_argument("--min-free-gb", type=float, default=25.0)
  args = ap.parse_args()

  if args.chunks == "all":
    chunks = list(range(1, 11))
  elif "," in args.chunks:
    chunks = [int(x) for x in args.chunks.split(",") if x.strip()]
  else:
    chunks = list(range(1, int(args.chunks) + 1))

  failed: list[int] = []
  for c in chunks:
    try:
      download_chunk(c, args.dest, args.dl_dir, args.min_free_gb)
    except Exception as e:  # noqa: BLE001
      print(f"[download] chunk {c} FAILED: {e}", file=sys.stderr, flush=True)
      failed.append(c)
      if free_gb(args.dest) < args.min_free_gb:
        break
  if failed:
    print(f"[download] incomplete chunks: {failed}")
    sys.exit(1)
  print("[download] all requested chunks extracted")


if __name__ == "__main__":
  main()
