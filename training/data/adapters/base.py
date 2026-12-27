from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterator

from training.data.schema import UnifiedSample


class SourceAdapter:
  def __init__(self, name: str, spec: dict[str, Any], data_root: Path, local_path: Path | None = None) -> None:
    self.name = name
    self.spec = spec
    self.data_root = Path(data_root)
    env_key = spec.get("local_path_env") or f"HELIORA_{name.upper()}_ROOT"
    env_path = os.environ.get(str(env_key), "").strip()
    self.local_path = Path(local_path) if local_path else (Path(env_path) if env_path else None)

  @property
  def login_required(self) -> bool:
    return bool(self.spec.get("login_required"))

  @property
  def deploy_ok(self) -> bool:
    return bool(self.spec.get("deploy_ok"))

  def local_roots(self) -> list[Path]:
    roots: list[Path] = []
    if self.local_path is not None:
      roots.append(self.local_path)
    roots.extend([self.data_root / "sources" / self.name, self.data_root / self.name])
    extra = self.spec.get("local_path_env")
    if extra:
      val = os.environ.get(str(extra), "").strip()
      if val:
        roots.insert(0, Path(val))
    # de-dupe while preserving order
    seen = set()
    out = []
    for r in roots:
      key = str(r)
      if key not in seen:
        seen.add(key)
        out.append(r)
    return out

  def available_without_login(self) -> bool:
    return (not self.login_required) and self.has_local_sample()

  def has_local_sample(self) -> bool:
    return False

  def iter_samples(self, max_samples: int = 1) -> Iterator[UnifiedSample]:
    raise NotImplementedError

  def missing_reason(self) -> str:
    if self.login_required:
      return f"{self.name} needs free registration/login: {self.spec.get('notes', '')}"
    return f"{self.name} sample not found under {self.local_roots()}"
