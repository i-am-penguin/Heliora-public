#!/usr/bin/env python3
"""Fail when a batch_runner report has a failing scenario that is not a known failure."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

KNOWN_FAILURES_PATH = Path(__file__).resolve().parent / "ci_known_failures.txt"


def read_known(path: Path) -> set[str]:
  lines = (line.split("#")[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
  return {line for line in lines if line}


def compare(results: list[dict], known: set[str]) -> tuple[list[str], list[str]]:
  """Return (new failures, known failures that now pass)."""
  failed = {r["scenario"] for r in results if r["status"] not in ("PASS", "WARN")}
  passed = {r["scenario"] for r in results} - failed
  return sorted(failed - known), sorted(known & passed)


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("report", type=Path, help="JSON report written by batch_runner.py")
  parser.add_argument("--known", type=Path, default=KNOWN_FAILURES_PATH)
  args = parser.parse_args()

  results = json.loads(args.report.read_text(encoding="utf-8"))["results"]
  if not results:
    print("FAIL the report has no scenarios")
    return 1

  new, fixed = compare(results, read_known(args.known))
  for name in fixed:
    print(f"FIXED {name}: remove it from {args.known.name}")
  for name in new:
    print(f"FAIL {name}: passed before, fails now")
  print(f"{len(results)} scenarios, {len(new)} new failures, {len(fixed)} known failures fixed")
  return 1 if new else 0


if __name__ == "__main__":
  raise SystemExit(main())
