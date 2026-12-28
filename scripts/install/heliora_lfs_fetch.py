#!/usr/bin/env python3
"""Replace Git LFS pointer files in an openpilot tree with real content.
Sources, in order: local trees (e.g. the sunnypilot backup), comma LFS, sunnypilot LFS (GitHub, Hugging Face)."""
import hashlib, json, os, sys, urllib.request
ROOT = sys.argv[1] if len(sys.argv) > 1 else "/data/openpilot"
LOCAL = [d for d in ("/data/openpilot.heliora.bak", "/data/safe_staging/old_openpilot", "/data/openpilot.heliora.failed") if os.path.isdir(d) and os.path.realpath(d) != os.path.realpath(ROOT)]
SERVERS = ["https://gitlab.com/commaai/openpilot-lfs.git/info/lfs/objects/batch",
           "https://github.com/sunnypilot/sunnypilot.git/info/lfs/objects/batch",
           "https://huggingface.co/sunnypilot/sunnypilot-lfs.git/info/lfs/objects/batch",
           "https://github.com/commaai/openpilot.git/info/lfs/objects/batch"]
HDR = {"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"}

def walk(root, small_only):
  for d, dirs, files in os.walk(root):
    dirs[:] = [x for x in dirs if x != ".git"]
    for f in files:
      p = os.path.join(d, f)
      if os.path.islink(p): continue
      try:
        if small_only and os.path.getsize(p) > 300: continue
      except OSError: continue
      yield p

ptrs = {}
for p in walk(ROOT, True):
  try: t = open(p, "rb").read()
  except OSError: continue
  if not t.startswith(b"version https://git-lfs"): continue
  kv = dict(l.split(" ", 1) for l in t.decode().strip().splitlines() if " " in l)
  ptrs.setdefault(kv["oid"].split(":")[1], [int(kv["size"]), []])[1].append(p)
total = len(ptrs)
print(f"missing files: {sum(len(v[1]) for v in ptrs.values())} ({total} unique)", flush=True)

def put(o, data):
  for p in ptrs[o][1]:
    tmp = p + ".lfstmp"; open(tmp, "wb").write(data); os.replace(tmp, p)
  del ptrs[o]

# 1) local copies with the same relative path, verified by hash
for o in list(ptrs):
  for p in ptrs[o][1]:
    rel = os.path.relpath(p, ROOT); hit = None
    for L in LOCAL:
      c = os.path.join(L, rel)
      try:
        if os.path.getsize(c) == ptrs[o][0]:
          data = open(c, "rb").read()
          if hashlib.sha256(data).hexdigest() == o: hit = data; break
      except OSError: pass
    if hit is not None: put(o, hit); break
print(f"from local copies: {total - len(ptrs)}; still missing: {len(ptrs)}", flush=True)

# 2) LFS servers
for url in SERVERS:
  if not ptrs: break
  oids = list(ptrs)
  for i in range(0, len(oids), 100):
    chunk = oids[i:i+100]
    body = json.dumps({"operation": "download", "transfers": ["basic"], "objects": [{"oid": o, "size": ptrs[o][0]} for o in chunk]}).encode()
    try: resp = json.load(urllib.request.urlopen(urllib.request.Request(url, body, HDR), timeout=60))
    except Exception as e: print(f"  server {url.split('/')[2]} unavailable: {e}", flush=True); break
    for obj in resp.get("objects", []):
      o = obj["oid"]
      if o not in ptrs or "actions" not in obj: continue
      try:
        a = obj["actions"]["download"]
        data = urllib.request.urlopen(urllib.request.Request(a["href"], headers=a.get("header", {})), timeout=600).read()
        if hashlib.sha256(data).hexdigest() != o: raise ValueError("hash mismatch")
        name = os.path.relpath(ptrs[o][1][0], ROOT); put(o, data)
        print(f"  [{total - len(ptrs)}/{total}] {name}", flush=True)
      except Exception as e: print(f"  retry later {o[:12]}: {e}", flush=True)
print(f"DONE. restored {total - len(ptrs)}/{total}; failed: {len(ptrs)}")
for o, (s, ps) in list(ptrs.items())[:30]: print("  FAILED", os.path.relpath(ps[0], ROOT))
