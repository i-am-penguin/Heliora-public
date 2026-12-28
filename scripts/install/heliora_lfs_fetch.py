#!/usr/bin/env python3
"""Replace Git LFS pointers in an openpilot tree with the real files. Only needs the standard library.

Tries copies already on the comma first, then the LFS servers of comma and sunnypilot. Every file is checked by its hash.
Files that the comma does not use are removed instead of downloaded.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

from heliora_verify_release import BUILD_ONLY, lfs_pointers

LOCAL_TREES = ("/data/openpilot", "/data/openpilot.heliora.bak", "/data/safe_staging/old_openpilot", "/data/openpilot.heliora.failed")
SERVERS = (
  "https://gitlab.com/commaai/openpilot-lfs.git/info/lfs/objects/batch",
  "https://github.com/sunnypilot/sunnypilot.git/info/lfs/objects/batch",
  "https://huggingface.co/sunnypilot/sunnypilot-lfs.git/info/lfs/objects/batch",
)
HEADERS = {"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"}


def remove_build_only(root: Path, pointers: list[str]) -> None:
  names = [p for p in pointers if p in BUILD_ONLY]
  for name in names:
    (root / name).unlink()
  if names and (root / ".git").exists():
    # so that git status, and the version on the screen, stay clean
    subprocess.run(["git", "-C", str(root), "update-index", "--skip-worktree", "--", *names], check=True)
  print(f"not needed on the comma, removed: {len(names)}")


def parse_pointer(path: Path) -> tuple[str, int]:
  text = path.read_text()
  oid, size = re.search(r"^oid sha256:([0-9a-f]{64})$", text, re.M), re.search(r"^size (\d+)$", text, re.M)
  if oid is None or size is None:
    raise ValueError(f"damaged LFS pointer: {path}")
  return oid[1], int(size[1])


def write(path: Path, data: bytes) -> None:
  tmp = path.with_name(path.name + ".lfstmp")
  tmp.write_bytes(data)
  tmp.chmod(path.stat().st_mode)
  tmp.replace(path)


def from_local(root: Path, name: str, oid: str, size: int) -> bytes | None:
  for tree in map(Path, LOCAL_TREES):
    path = tree / name
    if tree.resolve() != root.resolve() and path.is_file() and path.stat().st_size == size:
      data = path.read_bytes()
      if hashlib.sha256(data).hexdigest() == oid:
        return data
  return None


def from_server(url: str, missing: dict[str, tuple[str, int]]) -> dict[str, bytes]:
  """The files that this server has, by oid"""
  found: dict[str, bytes] = {}
  objects = [{"oid": oid, "size": size} for oid, size in sorted(set(missing.values()))]
  for i in range(0, len(objects), 100):
    body = json.dumps({"operation": "download", "transfers": ["basic"], "objects": objects[i:i + 100]}).encode()
    with urllib.request.urlopen(urllib.request.Request(url, body, HEADERS), timeout=60) as r:
      answers = json.load(r).get("objects", [])
    for answer in answers:
      action = answer.get("actions", {}).get("download")
      if action is None:
        continue
      try:
        with urllib.request.urlopen(urllib.request.Request(action["href"], headers=action.get("header", {})), timeout=600) as r:
          data = r.read()
      except OSError as e:
        print(f"  {answer['oid'][:12]}: {e}")
        continue
      if hashlib.sha256(data).hexdigest() == answer["oid"]:
        found[answer["oid"]] = data
  return found


def main() -> int:
  root = Path(sys.argv[1] if len(sys.argv) > 1 else "/data/openpilot")
  remove_build_only(root, lfs_pointers(root))

  missing = {name: parse_pointer(root / name) for name in lfs_pointers(root)}
  total = len(missing)
  for name, (oid, size) in list(missing.items()):
    if (data := from_local(root, name, oid, size)) is not None:
      write(root / name, data)
      del missing[name]

  for url in SERVERS:
    if not missing:
      break
    try:
      found = from_server(url, missing)
    except (OSError, ValueError) as e:
      print(f"{url.split('/')[2]} is not available: {e}")
      continue
    for name in [n for n, (oid, _) in missing.items() if oid in found]:
      write(root / name, found[missing.pop(name)[0]])

  print(f"LFS files restored: {total - len(missing)}; failed: {len(missing)}")
  for name in missing:
    print(f"  FAILED {name}")
  return 1 if missing else 0


if __name__ == "__main__":
  # refuse a wrong path before removing anything
  if len(sys.argv) > 1 and not os.path.isfile(os.path.join(sys.argv[1], "launch_openpilot.sh")):
    sys.exit(f"{sys.argv[1]} is not an openpilot tree")
  sys.exit(main())
