"""Optional Hugging Face auth. HF_TOKEN is used when present; ungated sources still work without it."""
from __future__ import annotations

import os
from pathlib import Path


def hf_token() -> str | None:
  for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
    val = os.environ.get(key, "").strip()
    if val:
      return val
  return None


def hf_headers() -> dict[str, str]:
  token = hf_token()
  return {"Authorization": f"Bearer {token}"} if token else {}


def hf_hub_download_optional(repo_id: str, filename: str, local_dir: Path, repo_type: str = "dataset") -> Path | None:
  """Download a Hub file if possible. Gated repos need HF_TOKEN; otherwise return None."""
  try:
    from huggingface_hub import hf_hub_download
  except ImportError:
    return None
  token = hf_token()
  try:
    path = hf_hub_download(
      repo_id=repo_id,
      filename=filename,
      repo_type=repo_type,
      local_dir=str(local_dir),
      token=token,
    )
    return Path(path)
  except Exception as e:  # noqa: BLE001
    print(f"[hf] {repo_id}/{filename} unavailable ({e}); falling back to ungated/local copies")
    return None
