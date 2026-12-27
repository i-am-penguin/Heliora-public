#!/usr/bin/env python3
"""Smoke-load one sample from every source that is usable without a login."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.data.adapters.registry import list_adapters, load_adapter, load_manifest


def run_smoke(data_root: Path, local_paths: dict[str, Path] | None = None) -> dict:
  man = load_manifest()
  rows = []
  failures = []
  local_paths = local_paths or {}
  for name in list_adapters(man):
    spec = man["sources"][name]
    adapter = load_adapter(name, man, data_root, local_path=local_paths.get(name))
    row = {
      "name": name,
      "size": spec.get("size"),
      "license": spec.get("license"),
      "access": spec.get("access"),
      "login_required": bool(spec.get("login_required")),
      "deploy_ok": bool(spec.get("deploy_ok")),
      "status": "pending",
    }
    if adapter.login_required and not adapter.has_local_sample():
      row["status"] = "needs_owner_signup_or_local_path"
      row["detail"] = adapter.missing_reason()
      rows.append(row)
      continue
    if not adapter.has_local_sample() and spec.get("access") != "simulator":
      row["status"] = "public_but_sample_missing"
      row["detail"] = adapter.missing_reason()
      rows.append(row)
      continue
    try:
      samples = list(adapter.iter_samples(max_samples=1))
      if not samples:
        raise RuntimeError("adapter returned zero samples")
      s = samples[0]
      assert s.new_img.shape == (2, 6, 128, 256), s.new_img.shape
      assert s.target_plan.shape == (33, 15), s.target_plan.shape
      assert s.target_action.shape == (2,), s.target_action.shape
      row["status"] = "loaded"
      row["sample_id"] = s.segment_id
      row["region"] = s.region
      row["safety_weight"] = s.safety_weight
    except Exception as e:  # noqa: BLE001
      row["status"] = "load_failed"
      row["detail"] = str(e)
      failures.append(name)
    rows.append(row)
  report = {
    "data_root": str(data_root),
    "sources": rows,
    "loaded": [r["name"] for r in rows if r["status"] == "loaded"],
    "needs_owner_signup": [r["name"] for r in rows if str(r["status"]).startswith("needs_owner_signup")],
    "failures": failures,
  }
  return report


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--data-root", type=Path, default=Path("/home/ubuntu/heliora-data"))
  ap.add_argument("--output-json", type=Path, default=None)
  ap.add_argument("--local-path", action="append", default=[],
                  help="name=/path override, e.g. nuscenes=/data/nuscenes. Also reads NUSCENES_ROOT and BDD100K_ROOT.")
  args = ap.parse_args()
  local_paths = {}
  for item in args.local_path:
    name, path = item.split("=", 1)
    local_paths[name.strip()] = Path(path).expanduser()
  report = run_smoke(args.data_root, local_paths=local_paths)
  text = json.dumps(report, indent=2)
  print(text)
  if args.output_json:
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(text)
  # Fail only if a no-login source that should be loadable failed.
  must = []
  for r in report["sources"]:
    if (not r["login_required"]) and r["status"] not in ("loaded",):
      # OpenDV metadata is public; ONCE/BDD/KITTI/comma/synthetic/argoverse should load if samples exist.
      if r["status"] == "public_but_sample_missing" and r["name"] in ("once", "teslacam"):
        # ONCE Drive quota; TeslaCam needs the owner's USB folder on this VM.
        continue
      must.append(r["name"])
  if must or report["failures"]:
    raise SystemExit(f"smoke failed for: {must or report['failures']}")


if __name__ == "__main__":
  main()
