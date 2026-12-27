#!/usr/bin/env bash
# Resumable HTTPS pulls for nuScenes, nuPlan full logs, and Waymo HF mirrors.
# Never commit or redistribute the raw archives.
set -euo pipefail

ROOT="${HELIORA_DATA_ROOT:-/home/ubuntu/heliora-data}"
MIN_FREE_GB="${HELIORA_MIN_FREE_GB:-40}"
LOG="${HELIORA_GATED_LOG:-/tmp/heliora-gated-download.log}"
mkdir -p "$ROOT"/{dl,nuscenes,nuplan,waymo/motion,waymo/perception}
exec > >(tee -a "$LOG") 2>&1

free_gb() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
need_space() {
  local need="$1"
  local avail
  avail="$(free_gb)"
  if (( avail - need < MIN_FREE_GB )); then
    echo "[disk] skip ${need}G pull; avail=${avail}G min_free=${MIN_FREE_GB}G"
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
  curl -L -C - --retry 6 --retry-delay 8 --connect-timeout 30 -o "$dest" "$url"
}

echo "[$(date -Is)] gated download start avail=$(free_gb)G"

NS=https://d36yt3mvayqw5m.cloudfront.net/public/v1.0
NS_HF=https://huggingface.co/datasets/data-loader/nuScenes_raw_data/resolve/main

# --- nuScenes metadata, CAN bus, maps, mini ---
if need_space 1; then
  fetch "$NS/v1.0-trainval_meta.tgz" "$ROOT/dl/v1.0-trainval_meta.tgz" \
    || fetch "$NS_HF/v1.0-trainval_meta.tgz" "$ROOT/dl/v1.0-trainval_meta.tgz"
  mkdir -p "$ROOT/nuscenes"
  tar -xzf "$ROOT/dl/v1.0-trainval_meta.tgz" -C "$ROOT/nuscenes"
fi
if need_space 1; then
  fetch "$NS/can_bus.zip" "$ROOT/dl/nuscenes_can_bus.zip" \
    || fetch "$NS_HF/can_bus.zip" "$ROOT/dl/nuscenes_can_bus.zip"
  unzip -qo "$ROOT/dl/nuscenes_can_bus.zip" -d "$ROOT/nuscenes"
fi
if need_space 1; then
  fetch "$NS/nuScenes-map-expansion-v1.3.zip" "$ROOT/dl/nuScenes-map-expansion-v1.3.zip" \
    || fetch "$NS_HF/nuScenes-map-expansion-v1.3.zip" "$ROOT/dl/nuScenes-map-expansion-v1.3.zip"
  unzip -qo "$ROOT/dl/nuScenes-map-expansion-v1.3.zip" -d "$ROOT/nuscenes"
fi
if need_space 6; then
  fetch "$NS/v1.0-mini.tgz" "$ROOT/dl/v1.0-mini.tgz" \
    || fetch "$NS_HF/v1.0-mini.tgz" "$ROOT/dl/v1.0-mini.tgz"
  tar -xzf "$ROOT/dl/v1.0-mini.tgz" -C "$ROOT/nuscenes"
  rm -f "$ROOT/dl/v1.0-mini.tgz"
fi

# --- nuPlan maps + mini already present; add diverse train cities as disk allows ---
NP=https://motional-nuplan.s3.ap-northeast-1.amazonaws.com/public/nuplan-v1.1
if [[ ! -d "$ROOT/nuplan/nuplan-maps-v1.0" && ! -d "$ROOT/nuplan/maps" ]]; then
  if need_space 2; then
    fetch "$NP/nuplan-maps-v1.1.zip" "$ROOT/dl/nuplan-maps-v1.1.zip"
    unzip -qo "$ROOT/dl/nuplan-maps-v1.1.zip" -d "$ROOT/nuplan"
  fi
fi
if [[ ! -f "$ROOT/nuplan/mini_extracted/.extracted" ]]; then
  if need_space 12; then
    fetch "$NP/nuplan-v1.1_mini.zip" "$ROOT/dl/nuplan-v1.1_mini.zip"
    mkdir -p "$ROOT/nuplan/mini_extracted"
    unzip -qo "$ROOT/dl/nuplan-v1.1_mini.zip" -d "$ROOT/nuplan/mini_extracted"
    touch "$ROOT/nuplan/mini_extracted/.extracted"
    rm -f "$ROOT/dl/nuplan-v1.1_mini.zip"
  fi
fi

# Singapore first: left-hand traffic, different from US mini cities.
if need_space 40; then
  fetch "$NP/nuplan-v1.1_train_singapore.zip" "$ROOT/dl/nuplan-v1.1_train_singapore.zip"
  mkdir -p "$ROOT/nuplan/train_singapore"
  unzip -qo "$ROOT/dl/nuplan-v1.1_train_singapore.zip" -d "$ROOT/nuplan/train_singapore"
  rm -f "$ROOT/dl/nuplan-v1.1_train_singapore.zip"
fi
if need_space 45; then
  fetch "$NP/nuplan-v1.1_train_boston.zip" "$ROOT/dl/nuplan-v1.1_train_boston.zip"
  mkdir -p "$ROOT/nuplan/train_boston"
  unzip -qo "$ROOT/dl/nuplan-v1.1_train_boston.zip" -d "$ROOT/nuplan/train_boston"
  rm -f "$ROOT/dl/nuplan-v1.1_train_boston.zip"
fi
if need_space 40; then
  fetch "$NP/nuplan-v1.1_train_pittsburgh.zip" "$ROOT/dl/nuplan-v1.1_train_pittsburgh.zip"
  mkdir -p "$ROOT/nuplan/train_pittsburgh"
  unzip -qo "$ROOT/dl/nuplan-v1.1_train_pittsburgh.zip" -d "$ROOT/nuplan/train_pittsburgh"
  rm -f "$ROOT/dl/nuplan-v1.1_train_pittsburgh.zip"
fi

# --- Waymo Motion: scenario shards carry tracks; lidar_and_camera zips are sensor blobs ---
WM=https://huggingface.co/datasets/AnnaZhang/waymo_open_dataset_motion_v_1_3_0/resolve/main/uncompressed
if need_space 8; then
  fetch "$WM/scenario/validation/validation-batch-0002-100-150.zip" \
    "$ROOT/dl/waymo_scenario_validation_batch_0002.zip"
  mkdir -p "$ROOT/waymo/scenario"
  unzip -qo "$ROOT/dl/waymo_scenario_validation_batch_0002.zip" -d "$ROOT/waymo/scenario"
fi
if need_space 16; then
  fetch "$WM/scenario/validation/validation-batch-0001-0-100.zip" \
    "$ROOT/dl/waymo_scenario_validation_batch_0001.zip"
  mkdir -p "$ROOT/waymo/scenario"
  unzip -qo "$ROOT/dl/waymo_scenario_validation_batch_0001.zip" -d "$ROOT/waymo/scenario"
fi
for batch in validation-batch-0001-0-100.zip validation-batch-0002-100-200.zip; do
  if need_space 2; then
    fetch "$WM/lidar_and_camera/validation/$batch" "$ROOT/dl/waymo_lidar_$batch"
    unzip -qo "$ROOT/dl/waymo_lidar_$batch" -d "$ROOT/waymo/motion"
  fi
done

# --- Waymo Perception validation segments ---
python3 - <<'PY'
import json, os, subprocess, urllib.request
from pathlib import Path
root = Path(os.environ.get("HELIORA_DATA_ROOT", "/home/ubuntu/heliora-data"))
dest_dir = root / "waymo" / "perception"
dest_dir.mkdir(parents=True, exist_ok=True)
url = "https://huggingface.co/api/datasets/AnnaZhang/waymo_open_dataset_v_1_4_3/tree/main/individual_files/validation?limit=1000"
with urllib.request.urlopen(url, timeout=60) as r:
    items = json.load(r)
# Spread picks across the listing for scene diversity.
files = [it["path"].split("/")[-1] for it in items if str(it.get("path", "")).endswith(".tfrecord")]
print(f"[waymo-perception] listed {len(files)} validation segments")
if not files:
    raise SystemExit(0)
idxs = sorted(set(int(i * (len(files) - 1) / 7) for i in range(8)))
base = "https://huggingface.co/datasets/AnnaZhang/waymo_open_dataset_v_1_4_3/resolve/main/individual_files/validation"
for i in idxs:
    name = files[i]
    dest = dest_dir / name
    if dest.exists() and dest.stat().st_size > 0:
        print("[skip]", dest)
        continue
    print("[get]", name, flush=True)
    subprocess.check_call(["curl", "-L", "-C", "-", "--retry", "6", "--retry-delay", "8",
                           "-o", str(dest), f"{base}/{name}"])
print("[waymo-perception] done")
PY

# nuScenes trainval blobs: start with 01, add 02 only if disk still healthy.
if need_space 50; then
  fetch "$NS/v1.0-trainval01_blobs.tgz" "$ROOT/dl/v1.0-trainval01_blobs.tgz" \
    || fetch "$NS_HF/v1.0-trainval01_blobs.tgz" "$ROOT/dl/v1.0-trainval01_blobs.tgz"
  tar -xzf "$ROOT/dl/v1.0-trainval01_blobs.tgz" -C "$ROOT/nuscenes"
  rm -f "$ROOT/dl/v1.0-trainval01_blobs.tgz"
fi
if need_space 50; then
  fetch "$NS/v1.0-trainval02_blobs.tgz" "$ROOT/dl/v1.0-trainval02_blobs.tgz" \
    || fetch "$NS_HF/v1.0-trainval02_blobs.tgz" "$ROOT/dl/v1.0-trainval02_blobs.tgz"
  tar -xzf "$ROOT/dl/v1.0-trainval02_blobs.tgz" -C "$ROOT/nuscenes"
  rm -f "$ROOT/dl/v1.0-trainval02_blobs.tgz"
fi

echo "[$(date -Is)] gated download complete avail=$(free_gb)G"
du -sh "$ROOT"/* 2>/dev/null || true
