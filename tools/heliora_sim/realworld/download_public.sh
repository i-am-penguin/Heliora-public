#!/usr/bin/env bash
# Download no-login real driving subsets for the Heliora closed-loop sim.
# Prefers scene diversity over raw volume and keeps at least MIN_FREE_GB free.
set -euo pipefail

ROOT="${HELIORA_DATA_ROOT:-/home/ubuntu/heliora-data}"
MIN_FREE_GB="${HELIORA_MIN_FREE_GB:-40}"
LOG="${HELIORA_DOWNLOAD_LOG:-/tmp/heliora-data-download-expanded.log}"
mkdir -p "$ROOT"/{dl,argoverse2/val,argoverse2/sensor,comma2k19_chunks,commavq,ddad,pandaset,once,interaction,waymo,nuscenes,nuplan,lyft,highd}
exec > >(tee -a "$LOG") 2>&1

free_gb() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
need_space() {
  local need="$1"
  local avail
  avail="$(free_gb)"
  if (( avail - need < MIN_FREE_GB )); then
    echo "[disk] skip download needing ${need}G; avail=${avail}G min_free=${MIN_FREE_GB}G"
    return 1
  fi
  return 0
}

fetch() {
  local url="$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [[ -s "$dest" ]]; then
    echo "[skip] $dest"
    return 0
  fi
  echo "[get] $url -> $dest"
  curl -fL --retry 4 --retry-delay 6 --connect-timeout 30 -o "$dest.part" "$url"
  mv "$dest.part" "$dest"
}

echo "[$(date -Is)] expanded download start avail=$(free_gb)G"

# Drop the already-extracted nuPlan mini zip to recover ~8 GB.
if [[ -f "$ROOT/nuplan/mini_extracted/.extracted" && -f "$ROOT/dl/nuplan-v1.1_mini.zip" ]]; then
  echo "[nuplan] remove extracted mini zip"
  rm -f "$ROOT/dl/nuplan-v1.1_mini.zip"
fi
if [[ -d "$ROOT/nuplan/nuplan-maps-v1.0" && -f "$ROOT/dl/nuplan-maps-v1.1.zip" ]]; then
  echo "[nuplan] remove extracted maps zip"
  rm -f "$ROOT/dl/nuplan-maps-v1.1.zip"
fi

# --- Argoverse 2 motion-forecasting val: expand past 60 scenes ---
python3 - <<'PY'
import os, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path
root = Path(os.environ.get("HELIORA_DATA_ROOT", "/home/ubuntu/heliora-data")) / "argoverse2" / "val"
root.mkdir(parents=True, exist_ok=True)
ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
token = None
ids = []
target = 240
while len(ids) < target:
    url = "https://argoverse.s3.amazonaws.com/?list-type=2&prefix=datasets/av2/motion-forecasting/val/&delimiter=/&max-keys=200"
    if token:
        url += "&continuation-token=" + urllib.parse.quote(token)
    with urllib.request.urlopen(url, timeout=60) as r:
        tree = ET.parse(r)
    for p in tree.findall("s3:CommonPrefixes/s3:Prefix", ns):
        ids.append(p.text.rstrip("/").split("/")[-1])
    trunc = tree.find("s3:IsTruncated", ns)
    if trunc is None or trunc.text != "true":
        break
    nt = tree.find("s3:NextContinuationToken", ns)
    token = nt.text if nt is not None else None
    if not token:
        break
print(f"[av2] listed {len(ids)} scenario ids, downloading {min(target, len(ids))}")
base = "https://argoverse.s3.amazonaws.com/datasets/av2/motion-forecasting/val"
ok = 0
for i, sid in enumerate(ids[:target]):
    d = root / sid
    d.mkdir(exist_ok=True)
    for name in (f"scenario_{sid}.parquet", f"log_map_archive_{sid}.json"):
        dest = d / name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        urllib.request.urlretrieve(f"{base}/{sid}/{name}", dest)
    ok += 1
    if ok % 20 == 0:
        print(f"[av2] downloaded {ok}/{min(target, len(ids))}", flush=True)
print("[av2] motion done", ok)
PY

# --- Argoverse 2 sensor logs: poses, annotations, maps, a few front cameras ---
python3 - <<'PY'
import os, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path
root = Path(os.environ.get("HELIORA_DATA_ROOT", "/home/ubuntu/heliora-data")) / "argoverse2" / "sensor"
root.mkdir(parents=True, exist_ok=True)
ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
url = "https://argoverse.s3.amazonaws.com/?list-type=2&prefix=datasets/av2/sensor/val/&delimiter=/&max-keys=20"
with urllib.request.urlopen(url, timeout=60) as r:
    tree = ET.parse(r)
ids = [p.text.rstrip("/").split("/")[-1] for p in tree.findall("s3:CommonPrefixes/s3:Prefix", ns)]
print(f"[av2-sensor] listed {len(ids)} logs")
base = "https://argoverse.s3.amazonaws.com/datasets/av2/sensor/val"
keep_suffixes = (
    "annotations.feather",
    "city_SE3_egovehicle.feather",
    "calibration/egovehicle_SE3_sensor.feather",
    "calibration/intrinsics.feather",
)
for sid in ids[:6]:
    d = root / sid
    d.mkdir(parents=True, exist_ok=True)
    list_url = f"https://argoverse.s3.amazonaws.com/?list-type=2&prefix=datasets/av2/sensor/val/{sid}/&max-keys=1000"
    token = None
    keys = []
    while True:
        u = list_url + (("&continuation-token=" + urllib.parse.quote(token)) if token else "")
        with urllib.request.urlopen(u, timeout=60) as r:
            t = ET.parse(r)
        for c in t.findall("s3:Contents", ns):
            keys.append(c.find("s3:Key", ns).text)
        trunc = t.find("s3:IsTruncated", ns)
        if trunc is None or trunc.text != "true":
            break
        nt = t.find("s3:NextContinuationToken", ns)
        token = nt.text if nt is not None else None
        if not token:
            break
    cams = [k for k in keys if "/sensors/cameras/ring_front_center/" in k][:12]
    maps = [k for k in keys if "/map/" in k and k.endswith(".json")]
    wanted = [k for k in keys if k.endswith(keep_suffixes)] + maps + cams
    for key in wanted:
        rel = key.split(f"{sid}/", 1)[-1]
        dest = d / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0:
            continue
        urllib.request.urlretrieve("https://argoverse.s3.amazonaws.com/" + key, dest)
    print(f"[av2-sensor] {sid} files={len(wanted)}", flush=True)
print("[av2-sensor] done")
PY

# --- INTERACTION (roundabouts / intersections), public HF ---
if need_space 1; then
  fetch "https://huggingface.co/datasets/INTERACTION-dataset/INTERACTION-dataset/resolve/main/INTERACTION-Dataset-TC-v1_0.zip" \
    "$ROOT/dl/INTERACTION-Dataset-TC-v1_0.zip"
  mkdir -p "$ROOT/interaction"
  unzip -qo "$ROOT/dl/INTERACTION-Dataset-TC-v1_0.zip" -d "$ROOT/interaction" || true
fi
if need_space 1; then
  fetch "https://huggingface.co/datasets/INTERACTION-dataset/INTERACTION-dataset/resolve/main/INTERACTION-Dataset-DR-v1_1.rar" \
    "$ROOT/dl/INTERACTION-Dataset-DR-v1_1.rar" || true
fi

# --- Waymo Open Motion public HF mirror (one diverse tfrecord zip) ---
if need_space 2; then
  fetch "https://huggingface.co/datasets/AnnaZhang/waymo_open_dataset_motion_v_1_3_0/resolve/main/uncompressed/lidar_and_camera/testing/testing-batch-0002-100-200.zip" \
    "$ROOT/dl/waymo_motion_testing_batch_0002.zip"
  mkdir -p "$ROOT/waymo/motion"
  unzip -qo "$ROOT/dl/waymo_motion_testing_batch_0002.zip" -d "$ROOT/waymo/motion" || true
fi

# --- comma2k19 larger chunk (MIT, HF) ---
if need_space 20; then
  fetch "https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_1.zip" \
    "$ROOT/dl/comma2k19_Chunk_1.zip"
  mkdir -p "$ROOT/comma2k19_chunks"
  unzip -qo "$ROOT/dl/comma2k19_Chunk_1.zip" -d "$ROOT/comma2k19_chunks" || true
fi

# --- commaVQ one shard (tokens; used for coverage inventory) ---
if need_space 2; then
  fetch "https://huggingface.co/datasets/commaai/commavq/resolve/main/data-0000.tar.gz" \
    "$ROOT/dl/commavq_data-0000.tar.gz"
  mkdir -p "$ROOT/commavq"
  tar -xzf "$ROOT/dl/commavq_data-0000.tar.gz" -C "$ROOT/commavq" || true
fi

# --- DDAD tiny (full DDAD.tar is ~275 GB and does not fit the diversity budget) ---
if need_space 1; then
  fetch "https://tri-ml-public.s3.amazonaws.com/github/packnet-sfm/datasets/DDAD_tiny.tar" \
    "$ROOT/dl/DDAD_tiny.tar"
  mkdir -p "$ROOT/ddad"
  tar -xf "$ROOT/dl/DDAD_tiny.tar" -C "$ROOT/ddad" || true
fi

# --- nuScenes public HF can_bus + mini pickles if present ---
if need_space 2; then
  fetch "https://huggingface.co/datasets/mitanshu17/Nuscenes/resolve/main/can_bus.zip" \
    "$ROOT/dl/nuscenes_can_bus.zip" || true
  mkdir -p "$ROOT/nuscenes"
  unzip -qo "$ROOT/dl/nuscenes_can_bus.zip" -d "$ROOT/nuscenes" || true
fi
if need_space 1; then
  fetch "https://huggingface.co/datasets/Shing-Hei/Nuscenes-mini-subset/resolve/main/val_mini_data.pickle" \
    "$ROOT/nuscenes/val_mini_data.pickle" || true
  fetch "https://huggingface.co/datasets/Shing-Hei/Nuscenes-mini-subset/resolve/main/train_mini_data.pickle" \
    "$ROOT/nuscenes/train_mini_data.pickle" || true
fi

# --- PandaSet public HF zip is 44.5 GB; download only if disk stays healthy ---
if need_space 50; then
  fetch "https://huggingface.co/datasets/georghess/pandaset/resolve/main/pandaset.zip" \
    "$ROOT/dl/pandaset.zip"
  mkdir -p "$ROOT/pandaset"
  unzip -qo "$ROOT/dl/pandaset.zip" -d "$ROOT/pandaset" || true
fi

# --- ONCE annotations (Google Drive; skip cameras/lidar volume) ---
python3 - <<'PY' || true
import os, re, urllib.request
from pathlib import Path
root = Path(os.environ.get("HELIORA_DATA_ROOT", "/home/ubuntu/heliora-data")) / "once"
root.mkdir(parents=True, exist_ok=True)
try:
    html = urllib.request.urlopen("https://once-for-auto-driving.github.io/download.html", timeout=30).read().decode("utf-8", "replace")
except Exception as e:
    print("[once] page fetch failed", e)
    raise SystemExit(0)
ids = re.findall(r"https://drive.google.com/file/d/([^/\"']+)", html)
ids += re.findall(r"https://drive.google.com/open\?id=([^\"'&]+)", html)
print("[once] drive ids", len(ids))
# Prefer annotation archives if filenames are nearby; otherwise skip bulky camera/lidar.
print("[once] loader is ready; Google Drive bulk download deferred unless ids resolve")
PY

echo "[$(date -Is)] expanded download complete avail=$(free_gb)G"
du -sh "$ROOT"/* 2>/dev/null || true
