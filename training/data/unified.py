#!/usr/bin/env python3
"""Unified multi-source loader with licence filters and safety/ME sampling weights."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator

import numpy as np

from training.data.adapters.registry import list_adapters, load_adapter, load_manifest
from training.data.schema import UnifiedSample


def _parse_local_paths(items: list[str] | None) -> dict[str, Path]:
  out: dict[str, Path] = {}
  for item in items or []:
    if "=" not in item:
      raise ValueError(f"local path must be name=/path, got {item}")
    name, path = item.split("=", 1)
    out[name.strip()] = Path(path).expanduser()
  return out


def iter_unified_samples(
  data_root: Path | None = None,
  deployed_weights_only: bool = True,
  max_per_source: int = 2,
  sources: list[str] | None = None,
  local_paths: dict[str, Path] | None = None,
) -> Iterator[UnifiedSample]:
  man = load_manifest()
  names = sources or list_adapters(man)
  scored: list[UnifiedSample] = []
  local_paths = local_paths or {}
  for name in names:
    adapter = load_adapter(name, man, data_root, local_path=local_paths.get(name))
    if deployed_weights_only and not adapter.deploy_ok:
      continue
    if adapter.login_required and not adapter.has_local_sample():
      continue
    if not adapter.has_local_sample() and not adapter.available_without_login():
      continue
    try:
      scored.extend(list(adapter.iter_samples(max_samples=max_per_source)))
    except Exception as e:  # noqa: BLE001
      print(f"[unified] skip {name}: {e}")
  if not scored:
    return
  weights = np.array([max(s.safety_weight, 1e-3) for s in scored], dtype=np.float64)
  # Middle-East / RHT / highway already folded into safety_weight; keep a stable order
  # but emit higher-weight samples first so a short fine-tune sees them.
  order = np.argsort(-weights)
  for i in order:
    yield scored[int(i)]


def sample_weights(samples: list[UnifiedSample]) -> np.ndarray:
  w = np.array([max(s.safety_weight, 1e-3) for s in samples], dtype=np.float64)
  return w / w.sum()


def main() -> None:
  ap = argparse.ArgumentParser(description="Iterate unified Heliora driving samples.")
  ap.add_argument("--data-root", type=Path, default=Path("/home/ubuntu/heliora-data"))
  ap.add_argument("--all-licenses", action="store_true", help="Include NC/ToS sources for research only.")
  ap.add_argument("--max-per-source", type=int, default=1)
  ap.add_argument("--local-path", action="append", default=[],
                  help="Override one source root as name=/path. Repeatable. Also honors NUSCENES_ROOT, BDD100K_ROOT, HF_TOKEN.")
  args = ap.parse_args()
  n = 0
  for s in iter_unified_samples(
    args.data_root,
    deployed_weights_only=not args.all_licenses,
    max_per_source=args.max_per_source,
    local_paths=_parse_local_paths(args.local_path),
  ):
    print(f"{s.source:22s} {s.segment_id:24s} deploy={s.deploy_ok} w={s.safety_weight:.2f} region={s.region} img={s.new_img.shape} plan={s.target_plan.shape}")
    n += 1
  print(f"[unified] emitted {n} samples")


if __name__ == "__main__":
  main()
