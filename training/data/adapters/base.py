from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from training.data.schema import UnifiedSample


class SourceAdapter:
  def __init__(self, name: str, spec: dict[str, Any], data_root: Path) -> None:
    self.name = name
    self.spec = spec
    self.data_root = Path(data_root)

  @property
  def login_required(self) -> bool:
    return bool(self.spec.get("login_required"))

  @property
  def deploy_ok(self) -> bool:
    return bool(self.spec.get("deploy_ok"))

  def local_roots(self) -> list[Path]:
    return [self.data_root / "sources" / self.name, self.data_root / self.name]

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
