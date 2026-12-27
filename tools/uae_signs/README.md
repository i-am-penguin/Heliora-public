# Heliora UAE Traffic Sign Recognition & OSM Map Pipeline

## 1. Public Datasets & Licence Notes

| Dataset | Coverage | Licence | Notes |
| --- | --- | --- | --- |
| **GTSRB** (German Traffic Sign Recognition Benchmark) | Circular red-ring speed signs (30–120), no-overtaking, give way, stop | **CC0 1.0 Public Domain** | Commercial & personal use unrestricted; great pretraining backbone for circular speed limits. |
| **Mapillary Traffic Sign Dataset (MTSD)** | 400+ global sign classes incl. Middle East/GCC frames, gantries, roundabouts | **CC BY-NC-SA 4.0** | **Non-commercial / personal research only.** Do not redistribute weights trained on MTSD for commercial sale. |
| **UAE / GCC Traffic Sign Datasets (Roboflow / Kaggle)** | Bilingual Arabic/English UAE speed, school, Salik, roundabout signs | **CC BY 4.0** (verify per dataset card) | Attribution required. |
| **Heliora Synthetic Bilingual UAE Sign Generator** (`synth_uae_signs.py`) | All 32 UAE classes incl. Eastern Arabic numerals (`٠١٢٣٤٥٦٧٨٩`), 140/160 km/h, Abu Dhabi 80 km/h fog VMS, Dubai 30 km/h school zone | **MIT** (repo-owned) | Zero licence friction; fills UAE-specific gaps missing from European datasets. |
| **OpenStreetMap UAE Extract** (Geofabrik `gcc-states-latest.osm.pbf` / Overpass) | Speed limits, roundabouts, tunnels, Salik/Darb toll gates, school zones | **ODbL 1.0** | Must retain `© OpenStreetMap contributors` attribution in `metadata`. |

## 2. Pretrained Models & Licences

- **Torchvision MobileNetV3-Small / SSDLite-MobileNetV3** — **BSD-3-Clause** (permissive; default in `train_uae_signs.py`).
- **RT-DETR / PaddleDetection / HuggingFace Transformers** — **Apache-2.0** (permissive detector alternative).
- **Ultralytics YOLOv8n / YOLO11n** — **AGPL-3.0** (optional; requires AGPL compliance if redistributed).

## 3. Running on RTX 3090 (24 GB VRAM)

```bash
# 1. Generate synthetic bilingual UAE training supplement
python3 -m tools.uae_signs.synth_uae_signs --out-dir data/uae_signs_synth --samples-per-class 128

# 2. Train / fine-tune and export ONNX (opset 17) for comma four (Qualcomm QCS8550)
python3 -m tools.uae_signs.train_uae_signs --data-dir data/uae_signs_synth --out-dir models/uae_signs --epochs 30 --batch-size 128

# 3. Fast CPU smoke test (verifies training + ONNX export + onnx.checker)
python3 -m tools.uae_signs.train_uae_signs --smoke-test --out-dir /tmp/uae_sign_smoke

# 4. Build offline UAE OSM index (merges Overpass JSON with verified UAE seed corridors)
python3 -m tools.uae_signs.build_osm_uae --out openpilot/selfdrive/heliora/data/uae_map_features.json
```
