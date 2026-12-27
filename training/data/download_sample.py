#!/usr/bin/env python3
"""Download a small real comma2k19 sample (~120 MB) for local smoke testing.

comma2k19 is licensed under the MIT License (https://github.com/commaai/comma2k19).
Full dataset (~100 GB across 10 chunks) can be downloaded from Hugging Face:
  https://huggingface.co/datasets/commaai/comma2k19
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def download_comma2k19_sample(dest: Path) -> Path:
  dest = dest.expanduser().resolve()
  if (dest / "Example_1").exists():
    print(f"[download_sample] Already present: {dest / 'Example_1'}")
    return dest
  dest.parent.mkdir(parents=True, exist_ok=True)
  cmd = [
    "git", "clone", "--depth", "1",
    "https://github.com/commaai/comma2k19.git",
    str(dest),
  ]
  print(f"[download_sample] Running: {' '.join(cmd)}")
  subprocess.run(cmd, check=True)
  return dest


def main() -> None:
  ap = argparse.ArgumentParser(description="Download tiny comma2k19 sample segment (MIT).")
  ap.add_argument("--dest", type=Path, default=Path("/workspace/heliora-data/comma2k19_sample"))
  args = ap.parse_args()
  download_comma2k19_sample(args.dest)


if __name__ == "__main__":
  main()
