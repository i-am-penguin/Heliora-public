#!/usr/bin/env python3
"""Replace Git LFS pointer files in an openpilot tree with real content from comma's public LFS server."""
import hashlib, json, os, sys, urllib.request
ROOT = sys.argv[1] if len(sys.argv) > 1 else "/data/openpilot"
URL = "https://gitlab.com/commaai/openpilot-lfs.git/info/lfs/objects/batch"
HDR = {"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"}
ptrs = {}
for d, dirs, files in os.walk(ROOT):
  dirs[:] = [x for x in dirs if x != ".git"]
  for f in files:
    p = os.path.join(d, f)
    try:
      if os.path.islink(p) or os.path.getsize(p) > 300: continue
      t = open(p, "rb").read()
    except OSError: continue
    if not t.startswith(b"version https://git-lfs"): continue
    kv = dict(l.split(" ", 1) for l in t.decode().strip().splitlines() if " " in l)
    ptrs.setdefault(kv["oid"].split(":")[1], (int(kv["size"]), []))[1].append(p)
print(f"pointer files found: {sum(len(v[1]) for v in ptrs.values())} ({len(ptrs)} unique)")
ok = fail = 0; failed = []
oids = list(ptrs)
for i in range(0, len(oids), 100):
  chunk = oids[i:i+100]
  body = json.dumps({"operation": "download", "transfers": ["basic"], "objects": [{"oid": o, "size": ptrs[o][0]} for o in chunk]}).encode()
  resp = json.load(urllib.request.urlopen(urllib.request.Request(URL, body, HDR), timeout=60))
  for obj in resp["objects"]:
    o = obj["oid"]; paths = ptrs[o][1]
    try:
      a = obj["actions"]["download"]
      data = urllib.request.urlopen(urllib.request.Request(a["href"], headers=a.get("header", {})), timeout=300).read()
      if hashlib.sha256(data).hexdigest() != o: raise ValueError("hash mismatch")
      for p in paths:
        tmp = p + ".lfstmp"; open(tmp, "wb").write(data); os.replace(tmp, p)
      ok += len(paths)
    except Exception as e:
      fail += len(paths); failed += [f"{p}: {e}" for p in paths]
print(f"restored: {ok}  failed: {fail}")
for l in failed[:30]: print("  FAILED", l)
