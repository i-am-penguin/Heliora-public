from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import yaml


MANIFEST = Path(__file__).resolve().parents[1] / "sources.yaml"


def load_manifest(path: Path | None = None) -> dict[str, Any]:
  return yaml.safe_load((path or MANIFEST).read_text())


def load_adapter(
  name: str,
  manifest: dict[str, Any] | None = None,
  data_root: Path | None = None,
  local_path: Path | None = None,
):
  man = manifest or load_manifest()
  spec = man["sources"][name]
  mod_name, cls_name = spec["adapter"].split(":")
  cls = getattr(importlib.import_module(mod_name), cls_name)
  root = Path(data_root or man.get("defaults", {}).get("data_root", "/home/ubuntu/heliora-data"))
  return cls(name=name, spec=spec, data_root=root, local_path=local_path)


def list_adapters(manifest: dict[str, Any] | None = None) -> list[str]:
  man = manifest or load_manifest()
  return list(man["sources"])
