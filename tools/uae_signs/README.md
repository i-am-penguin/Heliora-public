# Heliora UAE Traffic Sign Recognition & OSM Map Pipeline

## 1. Public Datasets & Licence Notes

| Dataset | Coverage | Licence | Notes |
| --- | --- | --- | --- |
| **GTSRB / GTSDB** | German circular speed signs and full-frame detection | **Licence not stated** on the official ERDA archives | Not used for shipped weights. |
| **Mapillary Traffic Sign Dataset (MTSD)** | 400+ global sign classes | **CC BY-NC-SA 4.0** + Research Use License | Not used for shipped weights. |
| **DFG Traffic Sign Dataset** | Slovenian signs | **CC BY-NC-SA 4.0** | Not used for shipped weights. |
| **ArTS** (Mendeley, Saudi Arabia) | Real Arabic speed, stop, no-overtaking, roundabout crops | **CC BY 4.0** | Used for mapped-class compositing and the held-out real eval set. Attribution required. |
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

# 2. Fine-tune YOLOX-Nano from the official COCO checkpoint (never from scratch)
python3 -m tools.uae_signs.build_detect_dataset --out-dir data/uae_signs_detect --train-n 4000 --val-n 600 --arts-dir data/arts
python3 -m tools.uae_signs.finetune_yolox --data-dir data/uae_signs_detect --out-dir openpilot/selfdrive/heliora/models --epochs 30 --batch-size 32 --img-size 416

# 3. Fast CPU smoke test (verifies training + ONNX export + onnx.checker)
python3 -m tools.uae_signs.train_uae_signs --smoke-test --out-dir /tmp/uae_sign_smoke

# 4. Build offline UAE OSM index (merges Overpass JSON with verified UAE seed corridors)
python3 -m tools.uae_signs.build_osm_uae --out openpilot/selfdrive/heliora/data/uae_map_features.json
```
