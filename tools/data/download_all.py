#!/usr/bin/env python3
"""Heliora public driving-data downloader.

Downloads every dataset listed in tools/data/datasets.yaml (or a subset) with no
manual steps. Works on Linux cloud VMs, WSL and native Windows (Python 3.9+).

  python tools/data/download_all.py --dry-run                 # plan + access check, no downloads
  python tools/data/download_all.py --only comma2k19,argoverse2 --max-gb 50
  python tools/data/download_all.py --sample --only comma2k19  # tiny sample files only
  python tools/data/download_all.py --check-access            # access status per dataset

Features: HTTP Range resume of interrupted downloads, SHA-256 / MD5 verification
when the source publishes a checksum, size checks otherwise, a byte budget
(--max-gb), free-disk guard, and a JSON report at <root>/download_report.json.

Credentials (never printed):
  HF_TOKEN (or ~/.cache/huggingface/token)
  KAGGLE_USERNAME + KAGGLE_KEY (or ~/.kaggle/kaggle.json, or KAGGLE_API_TOKEN)
  NUSCENES_USER + NUSCENES_PASS      (optional: public HF mirror is used otherwise)
  CITYSCAPES_USER + CITYSCAPES_PASS  (account must be approved by Cityscapes admins)
  Waymo: gsutil/gcloud credentials of a Google account that accepted the Waymo terms
         (optional: public HF mirrors are used otherwise)
"""
from __future__ import annotations

import argparse
import base64
import csv
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote, urlencode

try:
  import requests
except ImportError:  # pragma: no cover
  sys.exit("Missing dependency 'requests'. Install with: pip install requests pyyaml")
try:
  import yaml
except ImportError:  # pragma: no cover
  sys.exit("Missing dependency 'pyyaml'. Install with: pip install requests pyyaml")

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "heliora-downloader/1.0 (+https://github.com/i-am-penguin/Heliora)"}
CHUNK = 1 << 20
GB = 1e9


def log(msg: str) -> None:
  print(msg, flush=True)


def human(n: float | None) -> str:
  if n is None:
    return "?"
  for unit in ("B", "KB", "MB", "GB", "TB"):
    if abs(n) < 1000 or unit == "TB":
      return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
    n /= 1000
  return f"{n:.1f} TB"


# --------------------------------------------------------------------------- credentials
def hf_token() -> str | None:
  for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
    if os.environ.get(k):
      return os.environ[k].strip()
  for p in (Path(os.environ.get("HF_HOME", "")) / "token" if os.environ.get("HF_HOME") else None,
            Path.home() / ".cache" / "huggingface" / "token"):
    if p and p.is_file():
      t = p.read_text(encoding="utf-8").strip()
      if t:
        return t
  return None


def kaggle_auth() -> tuple[dict, Any] | None:
  """Return (headers, basic_auth) for the Kaggle API, or None if no credentials."""
  user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
  if user and key:
    return {}, (user, key)
  cfg = Path(os.environ.get("KAGGLE_CONFIG_DIR", str(Path.home() / ".kaggle"))) / "kaggle.json"
  if cfg.is_file():
    try:
      j = json.loads(cfg.read_text(encoding="utf-8"))
      if j.get("username") and j.get("key"):
        return {}, (j["username"], j["key"])
    except Exception:
      pass
  tok = os.environ.get("KAGGLE_API_TOKEN")
  if not tok:
    p = Path(os.environ.get("KAGGLE_CONFIG_DIR", str(Path.home() / ".kaggle"))) / "access_token"
    if p.is_file():
      tok = p.read_text(encoding="utf-8").strip()
  if tok:
    return {"Authorization": f"Bearer {tok}"}, None
  return None


# --------------------------------------------------------------------------- budget
class Budget:
  def __init__(self, max_gb: float | None, root: Path, min_free_gb: float):
    self.limit = None if max_gb is None else int(max_gb * GB)
    self.used = 0
    self.root = root
    self.min_free = int(min_free_gb * GB)

  def remaining(self) -> float:
    return float("inf") if self.limit is None else max(0, self.limit - self.used)

  def fits(self, nbytes: int | None) -> bool:
    if nbytes is None:
      return self.remaining() > 0
    return nbytes <= self.remaining()

  def disk_ok(self, nbytes: int | None) -> bool:
    probe = self.root
    while not probe.exists() and probe.parent != probe:
      probe = probe.parent
    free = shutil.disk_usage(probe).free
    return free - (nbytes or 0) >= self.min_free


# --------------------------------------------------------------------------- file records
@dataclass
class Item:
  """One downloadable file."""
  rel: str                      # path relative to the dataset target dir
  size: int | None = None
  url: str | None = None
  headers: dict = field(default_factory=dict)
  auth: Any = None
  sha256: str | None = None
  md5: str | None = None
  kind: str = "http"            # http | gdrive | refresh (url fetched lazily)
  refresh: Any = None           # callable returning a fresh URL (signed URLs expire)
  gdrive_id: str | None = None


@dataclass
class Plan:
  ds: dict
  items: list[Item] = field(default_factory=list)
  access: str = "unknown"       # works | needs_hf_gate | needs_env_creds | blocked | missing_tool
  access_detail: str = ""
  note: str = ""
  special: str | None = None    # youtube | torrent
  special_data: Any = None


# --------------------------------------------------------------------------- HTTP download with resume
def _hash_file(path: Path, algo: str) -> str:
  h = hashlib.new(algo)
  with open(path, "rb") as f:
    for b in iter(lambda: f.read(8 << 20), b""):
      h.update(b)
  return h.hexdigest()


def verify(path: Path, item: Item) -> tuple[bool, str]:
  if not path.exists():
    return False, "missing"
  if item.sha256:
    ok = _hash_file(path, "sha256") == item.sha256.lower()
    return ok, "sha256 ok" if ok else "sha256 MISMATCH"
  if item.md5:
    ok = _hash_file(path, "md5") == item.md5.lower()
    return ok, "md5 ok" if ok else "md5 MISMATCH"
  if item.size is not None:
    ok = path.stat().st_size == item.size
    return ok, "size ok" if ok else f"size mismatch ({path.stat().st_size} != {item.size})"
  return True, "no checksum (present)"


def http_download(item: Item, dest: Path, budget: Budget, retries: int = 6) -> tuple[str, int]:
  """Download item to dest with Range resume. Returns (status, bytes_fetched_this_run)."""
  dest.parent.mkdir(parents=True, exist_ok=True)
  if dest.exists():
    ok, why = verify(dest, item)
    if ok:
      return "present", 0
    log(f"    re-downloading {item.rel}: {why}")
    dest.unlink()
  part = dest.with_name(dest.name + ".part")
  fetched = 0
  last_err = ""
  for attempt in range(retries):
    have = part.stat().st_size if part.exists() else 0
    url = item.refresh() if item.refresh else item.url
    headers = dict(UA)
    headers.update(item.headers)
    if have:
      headers["Range"] = f"bytes={have}-"
    try:
      with requests.get(url, headers=headers, auth=item.auth, stream=True, timeout=(30, 120), allow_redirects=True) as r:
        if r.status_code == 416 and have:
          # already complete? try to finalize
          if item.size is not None and have == item.size:
            break
          part.unlink(missing_ok=True)
          continue
        if r.status_code in (401, 403):
          return f"denied (HTTP {r.status_code})", fetched
        if r.status_code == 404:
          return "not found (HTTP 404)", fetched
        if r.status_code >= 400:
          last_err = f"HTTP {r.status_code}"
          time.sleep(min(60, 2 ** attempt))
          continue
        if have and r.status_code == 200:
          have = 0  # server ignored Range; start over
        mode = "ab" if have else "wb"
        with open(part, mode) as f:
          for chunk in r.iter_content(CHUNK):
            if not chunk:
              continue
            f.write(chunk)
            fetched += len(chunk)
            budget.used += len(chunk)
      size_now = part.stat().st_size
      if item.size is not None and size_now < item.size:
        last_err = f"short read {size_now}/{item.size}"
        continue
      break
    except (requests.RequestException, OSError) as e:
      last_err = type(e).__name__ + ": " + str(e)[:160]
      time.sleep(min(60, 2 ** attempt))
  else:
    return f"failed ({last_err})", fetched
  if not part.exists():
    return f"failed ({last_err or 'no data'})", fetched
  ok, why = verify(part, item)
  if not ok:
    part.unlink(missing_ok=True)
    return f"checksum failed ({why})", fetched
  os.replace(part, dest)
  return "downloaded", fetched


def gdrive_download(item: Item, dest: Path, budget: Budget) -> tuple[str, int]:
  dest.parent.mkdir(parents=True, exist_ok=True)
  if dest.exists() and (item.size is None or dest.stat().st_size == item.size):
    return "present", 0
  try:
    import gdown  # type: ignore
  except ImportError:
    return "missing tool (pip install gdown)", 0
  before = dest.stat().st_size if dest.exists() else 0
  try:
    try:
      gdown.download(id=item.gdrive_id, output=str(dest), quiet=True, resume=True)
    except TypeError:
      gdown.download(id=item.gdrive_id, output=str(dest), quiet=True)
  except Exception as e:  # noqa: BLE001
    return f"failed ({type(e).__name__}: {str(e)[:120]})", 0
  if not dest.exists():
    return "failed (gdown produced no file)", 0
  got = max(0, dest.stat().st_size - before)
  budget.used += got
  return "downloaded", got


# --------------------------------------------------------------------------- listing helpers
def _match(path: str, include: list[str] | None, exclude: list[str] | None) -> bool:
  if include and not any(fnmatch.fnmatch(path, p) for p in include):
    return False
  if exclude and any(fnmatch.fnmatch(path, p) for p in exclude):
    return False
  return True


def hf_headers() -> dict:
  t = hf_token()
  h = dict(UA)
  if t:
    h["Authorization"] = f"Bearer {t}"
  return h


def hf_repo_info(repo: str) -> dict:
  r = requests.get(f"https://huggingface.co/api/datasets/{repo}", headers=hf_headers(), timeout=60)
  return {"status": r.status_code, **(r.json() if r.headers.get("content-type", "").startswith("application/json") else {})}


def hf_access(repo: str) -> tuple[str, str]:
  """Return (access, detail) for a HF dataset repo using the saved token."""
  try:
    from huggingface_hub import auth_check  # type: ignore
    try:
      auth_check(repo, repo_type="dataset", token=hf_token())
      return "works", "auth_check ok"
    except Exception as e:  # noqa: BLE001
      name = type(e).__name__
      if name == "GatedRepoError":
        return "needs_hf_gate", "access not granted yet (gated)"
      if name in ("RepositoryNotFoundError",):
        return "blocked", "repo not found or private"
      # fall through to manual probe
  except ImportError:
    pass
  info = hf_repo_info(repo)
  if info["status"] == 404:
    return "blocked", "repo not found"
  gated = info.get("gated")
  files = [s["rfilename"] for s in info.get("siblings", [])
           if not s["rfilename"].startswith(".") and not s["rfilename"].lower().endswith(".md")]
  for f in files[:3] or ["README.md"]:
    h = requests.head(f"https://huggingface.co/datasets/{repo}/resolve/main/{quote(f)}", headers=hf_headers(),
                      allow_redirects=False, timeout=60)
    if h.status_code in (200, 301, 302, 307, 308):
      return "works", f"HTTP {h.status_code} on {f}"
    if h.status_code in (401, 403):
      if gated:
        return "needs_hf_gate", f"access not granted yet (gated: {gated})"
      return "blocked", f"HTTP {h.status_code} on {f}"
  return "blocked", "could not probe files"


def hf_list(repo: str, revision: str = "main") -> list[dict]:
  out: list[dict] = []
  url = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}?recursive=true&limit=1000"
  while url:
    r = requests.get(url, headers=hf_headers(), timeout=120)
    if r.status_code in (401, 403):
      raise PermissionError(f"HF listing denied for {repo} (HTTP {r.status_code})")
    r.raise_for_status()
    out.extend(x for x in r.json() if x.get("type") == "file")
    nxt = None
    link = r.headers.get("Link", "")
    m = re.search(r'<([^>]+)>;\s*rel="next"', link)
    if m:
      nxt = m.group(1)
    url = nxt
  return out


def hf_items(repo: str, include=None, exclude=None, subdir: str = "") -> list[Item]:
  items = []
  hdr = {}
  t = hf_token()
  if t:
    hdr["Authorization"] = f"Bearer {t}"
  for f in hf_list(repo):
    p = f["path"]
    if p == ".gitattributes":
      continue
    if not _match(p, include, exclude):
      continue
    lfs = f.get("lfs") or {}
    items.append(Item(rel=(subdir + "/" if subdir else "") + p, size=lfs.get("size", f.get("size")),
                      url=f"https://huggingface.co/datasets/{repo}/resolve/main/{quote(p)}",
                      headers=hdr, sha256=lfs.get("oid")))
  return items


S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def s3_list(bucket_url: str, prefix: str) -> list[tuple[str, int, str]]:
  out = []
  token = None
  while True:
    q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
    if token:
      q["continuation-token"] = token
    r = requests.get(bucket_url.rstrip("/") + "/?" + urlencode(q), headers=UA, timeout=120)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    for c in root.findall(S3_NS + "Contents"):
      key = c.findtext(S3_NS + "Key") or ""
      size = int(c.findtext(S3_NS + "Size") or 0)
      etag = (c.findtext(S3_NS + "ETag") or "").strip('"')
      if key.endswith("/") and size == 0:
        continue
      out.append((key, size, etag))
    if root.findtext(S3_NS + "IsTruncated") == "true":
      token = root.findtext(S3_NS + "NextContinuationToken")
    else:
      return out


def kaggle_get(path: str, **params) -> requests.Response:
  ka = kaggle_auth()
  headers = dict(UA)
  auth = None
  if ka:
    headers.update(ka[0])
    auth = ka[1]
  return requests.get("https://www.kaggle.com/api/v1/" + path, headers=headers, auth=auth, params=params,
                      timeout=120, stream=True)


def kaggle_files(ds: str) -> list[tuple[str, int]]:
  files, token = [], None
  while True:
    params = {"pageSize": 200}
    if token:
      params["pageToken"] = token
    r = kaggle_get(f"datasets/list/{ds}", **params)
    r.raise_for_status()
    j = r.json()
    for f in j.get("datasetFiles", []):
      files.append((f["name"], int(f.get("totalBytes") or 0)))
    token = j.get("nextPageToken") if j.get("hasNextPageToken") else None
    if not token:
      return files


# --------------------------------------------------------------------------- planners per method
def plan_hf(ds: dict, sample: bool) -> Plan:
  p = Plan(ds)
  repos = [ds["repo"]] + list(ds.get("extra_repos", []) if not sample else [])
  statuses = []
  for i, repo in enumerate(repos):
    acc, detail = hf_access(repo)
    statuses.append((repo, acc, detail))
    if acc != "works":
      continue
    inc = ds.get("include")
    if sample and ds.get("sample", {}).get("include"):
      inc = ds["sample"]["include"]
    try:
      p.items += hf_items(repo, inc, ds.get("exclude"), subdir="" if i == 0 else repo.split("/")[-1])
    except Exception as e:  # noqa: BLE001
      statuses[-1] = (repo, "blocked", f"listing failed: {e}")
  if sample and not ds.get("sample", {}).get("include") and p.items:
    p.items = sorted(p.items, key=lambda x: x.size or 0)[:1]
  bad = [s for s in statuses if s[1] != "works"]
  if all(s[1] == "works" for s in statuses):
    p.access = "works"
  elif any(s[1] == "needs_hf_gate" for s in statuses):
    p.access = "needs_hf_gate"
  else:
    p.access = "blocked"
  p.access_detail = "; ".join(f"{r}: {d}" for r, _, d in (bad or statuses))
  return p


def plan_http(ds: dict, sample: bool) -> Plan:
  p = Plan(ds, access="works", access_detail="public HTTPS")
  files = ds["files"][:1] if sample and len(ds["files"]) > 1 else ds["files"]
  if sample:
    files = sorted(ds["files"], key=lambda f: f.get("size", 0))
    files = [f for f in ds["files"] if "Test_GT" in f["url"]] or ds["files"][:1]
  for f in files:
    url = f["url"]
    size = f.get("size")
    if size is None:
      try:
        h = requests.head(url, headers=UA, allow_redirects=True, timeout=60)
        size = int(h.headers["Content-Length"]) if "Content-Length" in h.headers else None
        if h.status_code >= 400:
          p.access, p.access_detail = "blocked", f"HTTP {h.status_code} on {url}"
      except requests.RequestException as e:
        p.access, p.access_detail = "blocked", str(e)[:100]
    p.items.append(Item(rel=url.rsplit("/", 1)[-1], url=url, size=size, md5=f.get("md5"), sha256=f.get("sha256")))
  return p


def plan_s3(ds: dict, sample: bool) -> Plan:
  p = Plan(ds, access="works", access_detail="public S3 bucket (HTTPS listing)")
  base = ds["bucket_url"].rstrip("/")
  smp = ds.get("sample") if sample else None
  prefix = smp["prefix"] if smp else ds.get("prefix", "")
  try:
    listing = s3_list(base, prefix)
  except Exception as e:  # noqa: BLE001
    p.access, p.access_detail = "blocked", f"listing failed: {e}"
    return p
  strip = ds.get("strip_prefix", "")
  for key, size, etag in listing:
    rel = key[len(strip):] if strip and key.startswith(strip) else key
    if not smp and not _match(rel, ds.get("include"), ds.get("exclude")):
      continue
    md5 = etag if re.fullmatch(r"[0-9a-f]{32}", etag or "") else None
    p.items.append(Item(rel=rel, size=size, url=f"{base}/{quote(key)}", md5=md5))
  if smp and not smp.get("single"):
    p.items = sorted(p.items, key=lambda x: x.size or 0)[:1]
  return p


def plan_kaggle(ds: dict, sample: bool) -> Plan:
  p = Plan(ds)
  if kaggle_auth() is None:
    p.access, p.access_detail = "needs_env_creds", "set KAGGLE_USERNAME/KAGGLE_KEY or ~/.kaggle/kaggle.json"
    return p
  kd = ds["kaggle_dataset"]
  r = kaggle_get(f"datasets/view/{kd}")
  if r.status_code in (401, 403):
    p.access, p.access_detail = "blocked", f"Kaggle auth rejected (HTTP {r.status_code})"
    return p
  if r.status_code == 404:
    p.access, p.access_detail = "blocked", "Kaggle dataset not found"
    return p
  p.access, p.access_detail = "works", "Kaggle API credentials accepted"
  total = None
  try:
    total = int(r.json().get("totalBytes") or 0) or None
  except Exception:
    pass
  ka = kaggle_auth()
  hdr = dict(ka[0]) if ka else {}
  auth = ka[1] if ka else None
  smp_file = (ds.get("sample") or {}).get("file") if sample else None
  if smp_file:
    p.items.append(Item(rel=smp_file, url=f"https://www.kaggle.com/api/v1/datasets/download/{kd}/{quote(smp_file, safe='')}",
                        headers=hdr, auth=auth))
  elif ds.get("archive", True):
    p.items.append(Item(rel=kd.split("/")[-1] + ".zip", url=f"https://www.kaggle.com/api/v1/datasets/download/{kd}",
                        headers=hdr, auth=auth, size=total))
  else:
    for name, size in kaggle_files(kd):
      p.items.append(Item(rel=name, size=size, headers=hdr, auth=auth,
                          url=f"https://www.kaggle.com/api/v1/datasets/download/{kd}/{quote(name, safe='')}"))
  return p


def gdrive_folder_files(folder_id: str) -> list[dict]:
  try:
    import gdown  # type: ignore
  except ImportError:
    raise RuntimeError("gdown not installed (pip install gdown)")
  import contextlib
  import io
  with contextlib.redirect_stderr(io.StringIO()):
    res = gdown.download_folder(id=folder_id, skip_download=True, quiet=True, use_cookies=False)
  out = []
  for f in res or []:
    fid = getattr(f, "id", None)
    path = getattr(f, "path", None) or getattr(f, "local_path", "")
    if fid is None:
      m = re.search(r"id=([\w-]+)", getattr(f, "url", "") or "")
      fid = m.group(1) if m else None
    out.append({"id": fid, "path": str(path).replace("\\", "/")})
  return out


def plan_gdrive(ds: dict, sample: bool) -> Plan:
  p = Plan(ds)
  try:
    import gdown  # noqa: F401
  except ImportError:
    p.access, p.access_detail = "missing_tool", "pip install gdown"
    return p
  p.access, p.access_detail = "works", "public Google Drive folders"
  folders = ds["folders"][:1] if sample else ds["folders"]
  for fid in folders:
    try:
      for f in gdrive_folder_files(fid):
        if f["id"]:
          p.items.append(Item(rel=f["path"], kind="gdrive", gdrive_id=f["id"]))
    except Exception as e:  # noqa: BLE001
      p.note += f" folder {fid}: {type(e).__name__};"
  return p


def nuscenes_login(user: str, password: str) -> str | None:
  r = requests.post("https://cognito-idp.us-east-1.amazonaws.com/", timeout=60, headers={
    "Content-Type": "application/x-amz-json-1.1",
    "X-Amz-Target": "AWSCognitoIdentityProviderService.InitiateAuth"},
    data=json.dumps({"AuthFlow": "USER_PASSWORD_AUTH", "ClientId": "7fq5jvs5ffs1c50hd3toobb3b9",
                     "AuthParameters": {"USERNAME": user, "PASSWORD": password}, "ClientMetadata": {}}))
  if r.status_code != 200:
    return None
  return (r.json().get("AuthenticationResult") or {}).get("IdToken")


def plan_nuscenes(ds: dict, sample: bool) -> Plan:
  p = Plan(ds)
  if sample:
    p.access, p.access_detail = "works", "public v1.0-mini"
    p.items.append(Item(rel="v1.0-mini.tgz", url=ds["public_mini"]))
    return p
  user = os.environ.get("NUSCENES_USER") or os.environ.get("NUSCENES_EMAIL")
  pw = os.environ.get("NUSCENES_PASS") or os.environ.get("NUSCENES_PASSWORD")
  token = nuscenes_login(user, pw) if user and pw else None
  if token:
    p.access, p.access_detail = "works", "official nuScenes API login ok"
    region = os.environ.get("NUSCENES_REGION", "asia")
    for fn, md5 in ds["files"].items():
      api = f"https://o9k5xn5546.execute-api.us-east-1.amazonaws.com/v1/archives/v1.0/{fn}?region={region}&project=nuScenes"

      def refresh(api=api, token=token):
        rr = requests.get(api, headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"}, timeout=60)
        rr.raise_for_status()
        return rr.json()["url"]
      p.items.append(Item(rel=fn, md5=md5, refresh=refresh))
    return p
  why = "login failed" if (user and pw) else "NUSCENES_USER/NUSCENES_PASS not set"
  repo = ds.get("fallback_hf_repo")
  if repo:
    acc, detail = hf_access(repo)
    if acc == "works":
      p.items = hf_items(repo)
      p.access, p.access_detail = "works", f"official API: {why}; using public HF mirror {repo}"
      return p
  p.access, p.access_detail = "needs_env_creds", why
  return p


def cityscapes_session(user: str, pw: str) -> requests.Session | None:
  s = requests.Session()
  s.headers.update(UA)
  s.get("https://www.cityscapes-dataset.com/login", allow_redirects=False, timeout=60)
  r = s.post("https://www.cityscapes-dataset.com/login", data={"username": user, "password": pw, "submit": "Login"},
             allow_redirects=False, timeout=60)
  return s if r.status_code == 302 else None


def plan_cityscapes(ds: dict, sample: bool) -> Plan:
  p = Plan(ds)
  user, pw = os.environ.get("CITYSCAPES_USER"), os.environ.get("CITYSCAPES_PASS")
  if not user or not pw:
    p.access, p.access_detail = "needs_env_creds", "set CITYSCAPES_USER/CITYSCAPES_PASS (account needs admin approval)"
    return p
  s = cityscapes_session(user, pw)
  if s is None:
    p.access, p.access_detail = "blocked", "Cityscapes login failed"
    return p
  r = s.get("https://www.cityscapes-dataset.com/downloads/?list", allow_redirects=False, timeout=60)
  try:
    pkgs = {x["name"]: x for x in r.json()}
  except Exception:
    p.access, p.access_detail = "blocked", "account not approved yet (package list unavailable)"
    return p
  want = ds["packages"]
  avail = [n for n in want if n in pkgs]
  if not avail:
    p.access, p.access_detail = "blocked", "logged in, but no requested packages available (awaiting admin approval?)"
    return p
  p.access, p.access_detail = "works", f"{len(avail)}/{len(want)} packages available"
  if sample:
    avail = sorted(avail, key=lambda n: n)[:1]
  for n in avail:
    pid = pkgs[n]["packageID"]
    md5 = None
    try:
      md5 = s.get(f"https://www.cityscapes-dataset.com/md5-sum/?packageID={pid}", allow_redirects=False, timeout=60).text.split()[0]
    except Exception:
      pass
    url = f"https://www.cityscapes-dataset.com/file-handling/?packageID={pid}"

    def refresh(url=url, s=s):
      return url
    it = Item(rel=n, url=url, md5=md5)
    # keep session cookies: pass via a prepared request in http_download by using headers Cookie
    it.headers = {"Cookie": "; ".join(f"{c.name}={c.value}" for c in s.cookies)}
    p.items.append(it)
  return p


def gsutil_ok(bucket: str) -> tuple[bool, str]:
  exe = shutil.which("gsutil")
  if not exe:
    return False, "gsutil not installed"
  try:
    r = subprocess.run([exe, "ls", bucket], capture_output=True, text=True, timeout=120)
  except Exception as e:  # noqa: BLE001
    return False, f"gsutil error {e}"
  if r.returncode == 0:
    return True, "gsutil access ok"
  return False, "gsutil cannot list bucket (needs Google account that accepted Waymo terms)"


def plan_waymo(ds: dict, sample: bool) -> Plan:
  p = Plan(ds)
  ok, why = gsutil_ok(ds["buckets"][0])
  if ok:
    p.access, p.access_detail = "works", "official gs:// via gsutil"
    p.special, p.special_data = "gsutil", ds["buckets"]
    return p
  mirrors = ds.get("fallback_hf_repos", [])
  good = []
  for repo in mirrors:
    acc, _ = hf_access(repo)
    if acc == "works":
      good.append(repo)
  if good:
    for i, repo in enumerate(good[:1] if sample else good):
      items = hf_items(repo, subdir=repo.split("/")[-1])
      if sample:
        items = sorted(items, key=lambda x: x.size or 0)[:1]
      p.items += items
    p.access = "works"
    p.access_detail = f"official gs://: {why}; using public HF mirrors {', '.join(good)}"
    return p
  p.access, p.access_detail = "needs_env_creds", why
  return p


def plan_opendv(ds: dict, sample: bool, args) -> Plan:
  p = Plan(ds)
  p.access, p.access_detail = "works", "public sheet + HF annotations; videos via yt-dlp"
  p.items.append(Item(rel="meta/OpenDV-YouTube.csv", url=ds["sheet_csv"]))
  try:
    p.items += hf_items(ds["language_repo"], subdir="language")
  except Exception as e:  # noqa: BLE001
    p.note += f" language annotations listing failed: {e};"
  if not shutil.which("yt-dlp") and not _has_module("yt_dlp"):
    p.note += " yt-dlp not installed (pip install yt-dlp): videos will be skipped;"
  p.special = "youtube"
  return p


def _has_module(name: str) -> bool:
  import importlib.util
  return importlib.util.find_spec(name) is not None


def plan_torrent(ds: dict, sample: bool) -> Plan:
  p = Plan(ds)
  if shutil.which("aria2c"):
    p.access, p.access_detail = "works", "aria2c available"
  else:
    p.access, p.access_detail = "missing_tool", "install aria2c (apt install aria2 / winget install aria2.aria2)"
  p.special, p.special_data = "torrent", ds["torrents"]
  return p


PLANNERS = {
  "hf": lambda ds, s, a: plan_hf(ds, s),
  "http": lambda ds, s, a: plan_http(ds, s),
  "s3": lambda ds, s, a: plan_s3(ds, s),
  "kaggle": lambda ds, s, a: plan_kaggle(ds, s),
  "gdrive": lambda ds, s, a: plan_gdrive(ds, s),
  "nuscenes": lambda ds, s, a: plan_nuscenes(ds, s),
  "cityscapes": lambda ds, s, a: plan_cityscapes(ds, s),
  "waymo": lambda ds, s, a: plan_waymo(ds, s),
  "opendv": plan_opendv,
  "torrent": lambda ds, s, a: plan_torrent(ds, s),
}


# --------------------------------------------------------------------------- special downloads
def run_youtube(p: Plan, target: Path, budget: Budget, args) -> dict:
  csv_path = target / "meta" / "OpenDV-YouTube.csv"
  res = {"videos_total": 0, "videos_done": 0, "videos_failed": 0, "videos_skipped_budget": 0}
  if not csv_path.exists():
    return res
  rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
  if args.opendv_mini:
    rows = [r for r in rows if (r.get("Mini / Full Set") or "").strip().lower() == "mini"]
  res["videos_total"] = len(rows)
  vdir = target / "videos"
  vdir.mkdir(parents=True, exist_ok=True)
  done_ids = {f.stem for f in vdir.glob("*.mp4")} | {f.stem for f in vdir.glob("*.mkv")} | {f.stem for f in vdir.glob("*.webm")}
  limit = args.youtube_limit if args.youtube_limit is not None else (2 if args.sample else None)
  height = p.ds.get("max_height", 720)
  if shutil.which("yt-dlp"):
    base = ["yt-dlp"]
  elif _has_module("yt_dlp"):
    base = [sys.executable, "-m", "yt_dlp"]
  else:
    res["note"] = "yt-dlp missing"
    return res
  unavailable = target / "unavailable.txt"
  attempted = 0
  for r in rows:
    vid = (r.get("VideoID") or "").strip()
    if not vid:
      continue
    if vid in done_ids:
      res["videos_done"] += 1
      continue
    if limit is not None and attempted >= limit:
      break
    if budget.remaining() <= 0 or not budget.disk_ok(None):
      res["videos_skipped_budget"] += 1
      break
    attempted += 1
    if budget.limit is not None:
      # don't start a video unless at least 1.5 GB of budget is left (typical 720p OpenDV video)
      if budget.remaining() < 1.5 * GB and attempted > 1:
        res["videos_skipped_budget"] += 1
        break
    before = sum(f.stat().st_size for f in vdir.glob("*") if f.is_file())
    cmd = base + ["--no-progress", "--continue", "--retries", "5", "--fragment-retries", "5",]
    if budget.limit is not None:
      cmd += ["--max-filesize", str(int(budget.remaining()))]
    cmd += [
                  "-f", f"bv*[height<={height}][ext=mp4]+ba[ext=m4a]/b[height<={height}]/b",
                  "--merge-output-format", "mp4", "-o", str(vdir / "%(id)s.%(ext)s"),
                  f"https://www.youtube.com/watch?v={vid}"]
    try:
      rr = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
      ok = rr.returncode == 0
    except Exception:
      ok, rr = False, None
    after = sum(f.stat().st_size for f in vdir.glob("*") if f.is_file())
    budget.used += max(0, after - before)
    if ok:
      res["videos_done"] += 1
    else:
      res["videos_failed"] += 1
      with open(unavailable, "a", encoding="utf-8") as f:
        err = (rr.stderr.strip().splitlines() or [""])[-1] if rr else "exception"
        f.write(f"{vid}\t{err[:200]}\n")
  return res


def run_gsutil(p: Plan, target: Path) -> dict:
  exe = shutil.which("gsutil")
  out = {}
  for b in p.special_data:
    dst = target / b.replace("gs://", "")
    dst.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([exe, "-m", "cp", "-r", "-n", b + "/*", str(dst)], capture_output=True, text=True)
    out[b] = "ok" if r.returncode == 0 else "failed"
  return out


def run_torrent(p: Plan, target: Path) -> dict:
  exe = shutil.which("aria2c")
  if not exe:
    return {"status": "missing_tool aria2c"}
  target.mkdir(parents=True, exist_ok=True)
  out = {}
  for t in p.special_data:
    tf = target / t.rsplit("/", 1)[-1]
    if not tf.exists():
      rr = requests.get(t, headers=UA, timeout=120)
      tf.write_bytes(rr.content)
    r = subprocess.run([exe, "--seed-time=0", "--continue=true", "--dir", str(target), str(tf)], text=True)
    out[tf.name] = "ok" if r.returncode == 0 else "failed"
  return out


# --------------------------------------------------------------------------- main
def select(datasets: list[dict], only: str | None, include_optional: bool) -> list[dict]:
  if only:
    ids = [x.strip() for x in only.split(",") if x.strip()]
    known = {d["id"] for d in datasets}
    bad = [i for i in ids if i not in known]
    if bad:
      sys.exit(f"Unknown dataset id(s): {', '.join(bad)}. Known: {', '.join(sorted(known))}")
    return [d for d in datasets if d["id"] in ids]
  return [d for d in datasets if include_optional or not d.get("optional")]


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description="Download Heliora's public driving datasets (resumable, verified).")
  ap.add_argument("--config", type=Path, default=HERE / "datasets.yaml")
  ap.add_argument("--root", type=Path, default=None, help="download root (default ~/heliora-data/public, or $HELIORA_DATA_ROOT)")
  ap.add_argument("--only", help="comma-separated dataset ids")
  ap.add_argument("--include-optional", action="store_true", help="also download datasets marked optional")
  ap.add_argument("--max-gb", type=float, default=None, help="stop starting new files once this many GB were fetched this run")
  ap.add_argument("--min-free-gb", type=float, default=5.0, help="keep at least this much disk free")
  ap.add_argument("--dry-run", action="store_true", help="plan and check access only")
  ap.add_argument("--check-access", action="store_true", help="only report access status per dataset")
  ap.add_argument("--sample", action="store_true", help="download only small sample files per dataset")
  ap.add_argument("--list", action="store_true", help="list dataset ids and exit")
  ap.add_argument("--youtube-limit", type=int, default=None, help="max OpenDV videos to fetch this run")
  ap.add_argument("--opendv-mini", action="store_true", help="OpenDV: only the mini subset (~28 h)")
  ap.add_argument("--skip-youtube", action="store_true", help="OpenDV: metadata and annotations only")
  ap.add_argument("--report", type=Path, default=None)
  args = ap.parse_args(argv)

  cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
  datasets = cfg["datasets"]
  if args.list:
    for d in datasets:
      print(f"{d['id']:36s} {d['method']:10s} {d.get('size_gb', '?'):>8} GB  {d['name']}")
    return 0
  root = args.root or Path(os.environ.get("HELIORA_DATA_ROOT", str(Path.home() / cfg.get("default_root", "heliora-data/public"))))
  root = root.expanduser()
  chosen = select(datasets, args.only, args.include_optional or bool(args.only))
  budget = Budget(args.max_gb, root, args.min_free_gb)
  dry = args.dry_run or args.check_access

  log(f"Heliora data root: {root}")
  log(f"HF token: {'found' if hf_token() else 'not found'} | Kaggle creds: {'found' if kaggle_auth() else 'not found'} | "
      f"nuScenes creds: {'set' if os.environ.get('NUSCENES_USER') else 'not set'} | "
      f"Cityscapes creds: {'set' if os.environ.get('CITYSCAPES_USER') else 'not set'}")
  report: dict[str, Any] = {"root": str(root), "dry_run": dry, "sample": args.sample, "datasets": {}}
  summary = []
  for ds in chosen:
    log(f"\n== {ds['id']}  [{ds['method']}]  {ds['name']}")
    try:
      p = PLANNERS[ds["method"]](ds, args.sample, args)
    except Exception as e:  # noqa: BLE001
      p = Plan(ds, access="blocked", access_detail=f"planning error: {type(e).__name__}: {str(e)[:150]}")
    target = root / ds.get("target", ds["id"])
    total = sum(i.size or 0 for i in p.items)
    known = all(i.size is not None for i in p.items) and bool(p.items)
    log(f"   access: {p.access} ({p.access_detail}){p.note}")
    if p.items:
      log(f"   files: {len(p.items)}  size: {human(total)}{'' if known else ' (some sizes unknown until download)'}")
    entry: dict[str, Any] = {"access": p.access, "detail": p.access_detail, "files": len(p.items),
                             "bytes": total, "target": str(target), "results": {}}
    if dry:
      for i in p.items[:5]:
        log(f"     - {i.rel}  {human(i.size)}")
      if len(p.items) > 5:
        log(f"     ... {len(p.items) - 5} more")
      if p.special == "youtube":
        log("     - videos/<VideoID>.mp4 via yt-dlp (one per row of the OpenDV list)")
      if p.special == "torrent":
        for t in p.special_data:
          log(f"     - torrent {t}")
      if p.special == "gsutil":
        for b in p.special_data:
          log(f"     - gsutil -m cp -r {b}")
      summary.append((ds["id"], p.access, len(p.items), total, "planned"))
      report["datasets"][ds["id"]] = entry
      continue

    counts: dict[str, int] = {}
    if p.access in ("works",) or p.items:
      for i in p.items:
        dest = target / i.rel
        if dest.exists():
          st = "present"
        else:
          remaining_need = i.size
          if not budget.fits(remaining_need):
            st = "skipped (budget)"
          elif not budget.disk_ok(remaining_need):
            st = "skipped (disk)"
          elif i.kind == "gdrive":
            st, _ = gdrive_download(i, dest, budget)
          else:
            st, _ = http_download(i, dest, budget)
        key = st.split(" (")[0]
        counts[key] = counts.get(key, 0) + 1
        if st not in ("present",) or len(p.items) <= 20:
          log(f"     {st:24s} {i.rel}")
    if p.special == "youtube" and not args.skip_youtube:
      entry["youtube"] = run_youtube(p, target, budget, args)
      log(f"     youtube: {entry['youtube']}")
    if p.special == "gsutil":
      entry["gsutil"] = run_gsutil(p, target)
    if p.special == "torrent":
      entry["torrent"] = run_torrent(p, target)
    entry["results"] = counts
    report["datasets"][ds["id"]] = entry
    summary.append((ds["id"], p.access, len(p.items), total, ", ".join(f"{k}={v}" for k, v in counts.items()) or "-"))

  log("\n==== Summary ====")
  log(f"{'dataset':36s} {'access':16s} {'files':>7s} {'size':>10s}  result")
  for did, acc, n, tot, res in summary:
    log(f"{did:36s} {acc:16s} {n:7d} {human(tot):>10s}  {res}")
  log(f"fetched this run: {human(budget.used)}")
  rp = args.report or (root / ("dry_run_report.json" if dry else "download_report.json"))
  try:
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"report: {rp}")
  except OSError as e:
    log(f"could not write report: {e}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
