#!/usr/bin/env python3
"""Replay one process on a log with the current tree. Used to compare master vs Heliora."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

from openpilot.selfdrive.test.process_replay.process_replay import replay_process_with_name
from openpilot.tools.lib.logreader import LogReader


def fingerprint(msgs) -> str:
  h = hashlib.sha256()
  for m in msgs:
    h.update(m.which().encode())
    h.update(m.as_builder().to_bytes())
  return h.hexdigest()


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--log", required=True)
  parser.add_argument("--process", required=True)
  parser.add_argument("--out", required=True)
  args = parser.parse_args()

  lr = LogReader(args.log)
  output = replay_process_with_name(args.process, lr, disable_progress=True)
  os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
  with open(args.out, "w", encoding="utf-8") as f:
    f.write(fingerprint(output) + "\n")
    f.write(f"messages={len(output)}\n")
    counts: dict[str, int] = {}
    for m in output:
      counts[m.which()] = counts.get(m.which(), 0) + 1
    for k in sorted(counts):
      f.write(f"{k}={counts[k]}\n")
  print(f"{args.process}: {len(output)} messages, sha256={fingerprint(output)}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
