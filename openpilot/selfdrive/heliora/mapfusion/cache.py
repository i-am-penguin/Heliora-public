"""On-disk cache so map fusion degrades gracefully on a phone hotspot."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

DEFAULT_CACHE = Path("/tmp/heliora_mapfusion_cache.json")


class MapCache:
  def __init__(self, path: Path | None = None, ttl_s: float = 120.0):
    self.path = path or DEFAULT_CACHE
    self.ttl_s = ttl_s
    self._mem: dict[str, Any] = {}
    self._load()

  def _load(self) -> None:
    try:
      if self.path.exists():
        self._mem = json.loads(self.path.read_text(encoding="utf-8"))
    except Exception:
      self._mem = {}

  def _save(self) -> None:
    try:
      self.path.write_text(json.dumps(self._mem), encoding="utf-8")
    except Exception:
      pass

  def get(self, key: str) -> Any | None:
    item = self._mem.get(key)
    if not item:
      return None
    if time.time() - float(item.get("t", 0)) > self.ttl_s:  # noqa: TID251  disk cache needs wall clock
      item["stale"] = True
    return item.get("v")

  def get_stale_ok(self, key: str) -> tuple[Any | None, bool]:
    item = self._mem.get(key)
    if not item:
      return None, False
    stale = time.time() - float(item.get("t", 0)) > self.ttl_s  # noqa: TID251
    return item.get("v"), stale

  def put(self, key: str, value: Any) -> None:
    self._mem[key] = {"t": time.time(), "v": value}  # noqa: TID251
    self._save()
