# Heliora public driving-data downloader

One command pulls every public driving dataset Heliora fine-tunes on, with no manual
steps. It runs on Linux cloud VMs, WSL2 and native Windows (Python 3.9+).

```bash
# Linux / WSL / cloud VM
pip install -r tools/data/requirements.txt
python tools/data/download_all.py --dry-run --include-optional   # plan + access check only
python tools/data/download_all.py                              # download the default set
python tools/data/download_all.py --only comma2k19,argoverse2 --max-gb 200
python tools/data/download_all.py --sample --only comma2k19    # tiny sample files
python tools/data/download_all.py --list                       # dataset ids
```

```powershell
# Windows (RTX 3090 PC): finds Python and installs missing dependencies itself
.\tools\data\download_all.ps1 --dry-run
.\tools\data\download_all.ps1 --root D:\heliora-data --max-gb 500
```

## Options

| Flag | Meaning |
| --- | --- |
| `--only a,b` | download only these dataset ids (see `--list`) |
| `--include-optional` | also fetch datasets marked `optional: true` in `datasets.yaml` (very large or secondary sets) |
| `--max-gb N` | stop starting new files once about N GB were fetched in this run |
| `--min-free-gb N` | keep at least N GB of disk free (default 5) |
| `--dry-run` | list files, sizes and access status; download nothing |
| `--check-access` | same as `--dry-run`, for a quick access report |
| `--sample` | only small sample files per dataset |
| `--root DIR` | download root (default `~/heliora-data/public`, or `$HELIORA_DATA_ROOT`) |
| `--youtube-limit N` | OpenDV-YouTube: fetch at most N videos this run |
| `--opendv-mini` | OpenDV-YouTube: only the mini subset (~28 h) |
| `--skip-youtube` | OpenDV-YouTube: metadata and language annotations only |

## Behaviour

- **Resume:** every file is written to `<name>.part` and continued with an HTTP `Range`
  request after an interruption. yt-dlp and aria2c resume their own partial files.
- **Verification:** SHA-256 is checked for Hugging Face LFS files (the LFS object id),
  MD5 for single-part S3 objects (ETag), nuScenes archives and Cityscapes packages.
  Other files are checked by size. Corrupt files are deleted and downloaded again.
- **Re-runs are safe:** finished files are reported as `present` and skipped.
- **Report:** `<root>/download_report.json` (or `dry_run_report.json`).

## Credentials

Secrets are read from the environment or the standard token files and never printed.

| Variable / file | Used for |
| --- | --- |
| `HF_TOKEN` or `~/.cache/huggingface/token` (`%USERPROFILE%\.cache\huggingface\token` on Windows) | Hugging Face datasets, including gated ones after access is granted |
| `KAGGLE_USERNAME` + `KAGGLE_KEY`, or `~/.kaggle/kaggle.json` | BDD100K and Lyft Kaggle mirrors |
| `NUSCENES_USER` + `NUSCENES_PASS` | official nuScenes download API. Optional: without them the public HF mirror `data-loader/nuScenes_raw_data` is used |
| `CITYSCAPES_USER` + `CITYSCAPES_PASS` | Cityscapes (the account must be approved by the Cityscapes admins) |
| gsutil / gcloud login of a Google account that accepted the Waymo terms | official Waymo `gs://` buckets. Optional: without it the public HF mirrors are used |
| `KITTI_USER` / `KITTI_PASS`, `MAPILLARY_USER` / `MAPILLARY_PASS` | not needed: KITTI comes from its public S3 mirror, Mapillary Vistas and MTSD from public HF mirrors |

## Datasets

`datasets.yaml` lists every source with its access method, approximate size, licence and target folder.

| id | Source | Method | Size |
| --- | --- | --- | --- |
| `comma2k19` | HF `commaai/comma2k19` (10 chunks) | hf | ~95 GB |
| `commavq` | HF `commaai/commavq` | hf | ~21 GB |
| `comma5k` | HF `commaai/comma5k` | hf | ~710 GB |
| `nvidia_physicalai_av` | HF `nvidia/PhysicalAI-Autonomous-Vehicles` (gated) | hf | ~133 TB |
| `nvidia_physicalai_nurec`, `nvidia_physicalai_halos`, `nvidia_cosmos_transfer1_av_sample` | gated NVIDIA AV sets | hf | 8 GB – 18 TB |
| `nvidia_cosmos_drive_dreams`, `nvidia_worldmodel_synthetic_av` | public NVIDIA synthetic AV sets | hf | 2.9 TB, 8.2 TB |
| `opendv_youtube` | OpenDV-YouTube list + language annotations + yt-dlp videos | opendv | ~14 GB metadata + videos |
| `youtube_driving_4k` | HF `jrguo/Youtube-Driving` | hf | ~256 GB |
| `drivingdojo` | HF `Yuqi1997/DrivingDojo` (+Extra1-5, gated) | hf | ~283 GB |
| `argoverse2` | public S3 `argoverse/datasets/av2/tars/` | s3 | ~2.1 TB |
| `nuscenes` | nuScenes API, fallback HF mirror | nuscenes | ~315 GB |
| `nuplan`, `nuplan_sensor_blobs` | public S3 `motional-nuplan` | s3 | ~1.2 TB, ~19 TB |
| `waymo_open` | `gs://` via gsutil, fallback HF mirrors | waymo | several TB |
| `bdd100k_kaggle_solesensei`, `bdd100k_kaggle_marquis03` | Kaggle BDD100K mirrors | kaggle | 8–10 GB |
| `bdd100k_videos_hf`, `bdd100k_hf_images` | HF BDD100K mirrors | hf | ~2 TB, ~8 GB |
| `lyft_kaggle` | Kaggle `philculliton/lyft-full-training-set` | kaggle | ~77 GB |
| `mapillary_vistas`, `mapillary_mtsd` | public HF mirrors | hf | ~29 GB, ~28 GB |
| `kitti` | public S3 mirror `avg-kitti` | s3 | ~608 GB |
| `cityscapes` | cityscapes-dataset.com | cityscapes | ~325 GB |
| `gtsrb`, `gtsdb_hf` | GTSRB (ERDA) and HF GTSRB detection | http, hf | < 1 GB |
| `once` | ONCE public Google Drive folders | gdrive | large |
| `zod`, `zod_mini_hf` | ZOD Academic Torrents (aria2c), HF mini mirror | torrent, hf | ~8.9 TB, ~30 GB |
| `pandaset`, `a2d2` | HF mirror, public S3 | hf, s3 | ~45 GB, ~2.5 TB |
| `japan_open_driving_sample`, `uk_road_dashcam`, `roadwork`, `virtual_kitti2` | HF | hf | 28–175 GB |
| `natix_multi_camera`, `roaddata_events` | gated HF samples | hf | < 5 GB |

Licences differ: comma2k19/commaVQ are MIT and BDD100K is BSD-3; nuScenes, Argoverse 2,
Waymo, Cityscapes and Mapillary are non-commercial. See the licence inventory in
`training/README.md` before using a dataset for deployed weights.
