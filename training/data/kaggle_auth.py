"""Kaggle credentials for Heliora dataset mirrors.

Reads KAGGLE_USERNAME / KAGGLE_KEY, otherwise ~/.kaggle/kaggle.json.
Never writes credentials into the repository.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def kaggle_creds() -> tuple[str, str] | None:
  user = os.environ.get("KAGGLE_USERNAME", "").strip()
  key = os.environ.get("KAGGLE_KEY", "").strip()
  if user and key:
    return user, key
  for path in (Path.home() / ".kaggle" / "kaggle.json", Path("/home/ubuntu/.kaggle/kaggle.json")):
    if not path.exists():
      continue
    try:
      data = json.loads(path.read_text())
    except Exception:
      continue
    user = str(data.get("username", "")).strip()
    key = str(data.get("key", "")).strip()
    if user and key:
      return user, key
  return None


def kaggle_available() -> bool:
  return kaggle_creds() is not None


def download_kaggle_dataset(slug: str, dest: Path) -> Path | None:
  """Download and unzip a Kaggle dataset if credentials exist. slug is owner/name."""
  creds = kaggle_creds()
  if creds is None:
    print(f"[kaggle] no credentials for {slug}; set KAGGLE_USERNAME/KAGGLE_KEY or ~/.kaggle/kaggle.json")
    return None
  dest = Path(dest)
  dest.mkdir(parents=True, exist_ok=True)
  marker = dest / ".kaggle_download_ok"
  if marker.exists():
    return dest
  user, key = creds
  env = os.environ.copy()
  env["KAGGLE_USERNAME"] = user
  env["KAGGLE_KEY"] = key
  try:
    import subprocess
    subprocess.run(
      ["kaggle", "datasets", "download", "-d", slug, "-p", str(dest), "--unzip"],
      check=True,
      env=env,
      capture_output=True,
      text=True,
    )
    marker.write_text(slug + "\n")
    return dest
  except Exception as e:  # noqa: BLE001
    print(f"[kaggle] download failed for {slug}: {e}")
    return None
