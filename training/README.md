# Heliora Driving Model Training Pipeline

## Run it on your Windows PC (RTX 3090) — 2 steps

1. Download the `training/pipeline` branch of the private Heliora repo (GitHub → Code → Download ZIP, branch `training/pipeline`) and unzip it. Or, if you use git: `git clone -b training/pipeline https://github.com/i-am-penguin/Heliora.git`.
2. Open the folder `training\windows`, right-click **`heliora_train.ps1`** → **Run with PowerShell**.

That's all. The script installs WSL2 + Ubuntu 24.04 if missing (if Windows asks for a restart, restart, open Ubuntu once to create your Linux user, then run the script again). It then sets up CUDA PyTorch, pulls the shipped model, downloads all 10 comma2k19 chunks (~95 GB, MIT), extracts features, runs Alpamayo-R1-10B 4-bit teacher labeling (falls back to the consensus teacher if the download, VRAM or install fails), trains, exports, evaluates against stock, runs the safety gate (held-out eval + sim suite), and writes the approved model and `SUMMARY.md`.

- Results are copied to `heliora_results\` next to the repo. Logs: `heliora_results\latest.log`.
- Re-running after an interruption resumes where it stopped. Start over with `.\heliora_train.ps1 -Fresh`.
- Options: `-Chunks 2` (only chunks 1–2), `-Smoke` (tiny CPU test), `-NoAlpamayo`, `-TeslaCamDir "E:\TeslaCam"` (TeslaCam hook; footage is ingested by `training/teslacam` and added to training).
- Keep ~150 GB free disk for all 10 chunks. If "Run with PowerShell" is blocked by policy, run `powershell -ExecutionPolicy Bypass -File .\heliora_train.ps1`.
- Estimated time on an RTX 3090: downloads 0.5–3 h (depends on internet), feature extraction ~2–4 h, Alpamayo labeling ~4–10 h (skipped automatically if unavailable), training < 1 h, eval + gate + compile check < 30 min. Roughly **8–18 h** end to end, mostly unattended.

---


This directory implements a safety-first, end-to-end **Teacher → Student Distillation & Policy Fine-Tuning Pipeline** for a 2026 Tesla Model Y (UAE, right-hand traffic) running openpilot 1.0 on **comma four**.

---

## 1. Openpilot 1.0 Model Architecture & Comma Four Compilation

At `master` (`015b618a1`, openpilot 1.0 era — [Release Notes](https://blog.comma.ai/1.0release/), [Model Card](https://blog.comma.ai/1.0release-model-card/)), openpilot ships two unified end-to-end driving models:

| Model | Target Hardware | Encoder | Params | Artifact in Repo |
| --- | --- | --- | --- | --- |
| **Scarab** (student / on-device) | **comma four** (Snapdragon 845 MAX, Adreno GPU) | FastViT-T12 (1 token/frame) | 34.3M total (27.9M pre-train + 6.4M RL post-train) | `openpilot/selfdrive/modeld/models/driving_supercombo.onnx` (67 MB, Opset 20, 440 nodes) |
| **Springbok** (teacher / eGPU) | comma four + **Chestnut** (RX 9060 8 GB, [blog](https://blog.comma.ai/chestnut/)) | ConvNeXt-XL (32 tokens/frame) | 375M total (12.5M RL post-train) | `openpilot/selfdrive/modeld/models/big_driving_tinygrad.safetensors` |

### Exact `driving_supercombo.onnx` Interface (Verified from ONNX Graph)
- **Inputs (7):**
  - `new_img`: `[2, 6, 128, 256]` `UINT8` — dual cameras (road + wide), 6-channel planar YUV420 (4 Y sub-planes + U + V, representing 512×256 full Y).
  - `desire`: `[8]` `FLOAT32` — rising-edge desire pulse (lane change / turn).
  - `traffic_convention`: `[1, 2]` `FLOAT32` — `[1, 0]` for LHD / right-hand traffic (UAE), `[0, 1]` for RHD.
  - `action_t`: `[1, 2]` `FLOAT32` — vehicle actuation lookahead `[lat_action_t, long_action_t]` (seconds).
  - `state_img_q`: `[2, 5, 6, 128, 256]` `UINT8` — 5-frame temporal image ring buffer.
  - `state_desire_q`: `[132, 1, 8]` `FLOAT32` — temporal desire queue.
  - `state_feat_q`: `[128, 1, 512]` `FLOAT32` — 128-step temporal feature queue.
- **Outputs (4):**
  - `outputs`: `[1, 2580]` `FLOAT32` — sliced via `output_slices` metadata into 15 heads, including `plan` (`slice(917, 1907)` = 33×15 means + 33×15 log-stds over `T_IDXS = 10*(i/32)^2`), `action` (`slice(2062, 2066)` = `[lat_accel, long_accel, lat_log_std, long_log_std]`), `lane_lines`, `road_edges`, `lead`, `meta`, `pose`, and `hidden_state`.
  - `next_state_img_q`, `next_state_desire_q`, `next_state_feat_q`.

### How Comma Trains It
Per [openpilot 0.11](https://blog.comma.ai/011release/) and [openpilot 1.0 Model Card](https://blog.comma.ai/1.0release-model-card/):
1. **World Model:** Trained on 10M unlabeled 1-minute fleet segments to predict future camera frames and reference plans.
2. **Policy Pre-training:** Supervised/self-supervised pre-training on 2M segments (Springbok 375M, Scarab 27.9M distilled from Springbok).
3. **RL Post-training:** Reinforcement learning inside the learned world model simulator updating only the temporal/residual policy heads (12.5M params for Springbok, 6.4M for Scarab).

### How Models Compile for Comma Four
Defined in `openpilot/selfdrive/modeld/SConscript`:
```bash
DEV=QCOM:IR3 IMAGE=1 FLOAT16=1 NOLOCALS=1 JIT_BATCH_SIZE=0 OPENPILOT_HACKS=1 \
  PYTHONPATH=tinygrad_repo python3 tinygrad_repo/examples/openpilot/compile_onnx.py \
  openpilot/selfdrive/modeld/models/driving_supercombo.onnx \
  openpilot/selfdrive/modeld/models/driving_tinygrad.safetensors --benchmark-runs 1
```
Our pipeline updates **only** the `FLOAT16` initializers of the Scarab policy heads (`plan`, `action`, and `on_policy.residual_action`, **3,923,428 trainable parameters**) directly inside `driving_supercombo.onnx`. Those heads are initialized from the same shipped ONNX, never from random weights. Because all 440 ONNX nodes, I/O shapes, Opset 20, and `output_slices` metadata remain 100% unchanged, tinygrad compilation for comma four is preserved without graph-surgery failures.

### Community Open-Source Training References
- [commaai/commavq](https://github.com/commaai/commavq) — Official MIT VQ-VAE driving token dataset & simulator baseline.
- [mbalesni/openpilot-pipeline](https://github.com/mbalesni/openpilot-pipeline) — Community PyTorch end-to-end training pipeline.
- [ElectronicElephant/openpilot-reimplementation](https://github.com/ElectronicElephant/openpilot-reimplementation) — PyTorch Supercombo re-implementation.
- [OpenDriveLab/Openpilot-Deepdive](https://github.com/OpenDriveLab/Openpilot-Deepdive) — Technical deep-dive into openpilot's architecture.
- [klebeer/openpilot-local-finetune](https://github.com/klebeer/openpilot-local-finetune) — Local fine-tuning scripts for openpilot models.
- [sahilapage/openpilot-distill-lab](https://github.com/sahilapage/openpilot-distill-lab) — Distillation experiments for openpilot.

---

## 2. Pretrained Open-Weight Driving Models Survey (Teacher → Student Distillation)

Instead of training from scratch, Heliora uses **Teacher → Student Distillation**:
1. **Offline Teachers (RTX 3090 or rented A100/H100):** Large open-weight driving/VLA models run offline over public driving clips to produce trajectory, lane, and lead pseudo-labels (`training/distill/teachers.py`), resampled to openpilot's 33-point `T_IDXS` horizon.
2. **On-Device Student (comma four):** Fine-tunes comma's shipped Scarab weights (`driving_supercombo.onnx`, MIT). Policy heads are loaded with `ScarabPolicyHeads.from_onnx`; the FastViT backbone stays frozen inside the stock ONNX feature extractor. Random / scratch initialization is rejected. Distillation uses open pretrained teachers (Alpamayo-R1-10B when a GPU fits, otherwise the Scarab+ground-truth consensus teacher) plus `SafetyFirstLoss` (3× lateral safety weight, 2× under-braking penalty, anti-forgetting anchor to stock Scarab). Default fine-tune LR is `1e-4`.

| Model | Source / URL | Size / Arch | License | Fits RTX 3090 (24 GB)? | Recommended Role in Heliora |
| --- | --- | --- | --- | --- | --- |
| **NVIDIA Alpamayo 2 Super** | [HF](https://huggingface.co/nvidia/Alpamayo2-Super) / [Blog](https://blogs.nvidia.com/blog/alpamayo-2-super-open-model-now-available/) | Frontier Cosmos-3 Reasoner VLA + RL | **NVIDIA Open Model License** (commercial & personal use allowed) | Cloud GPU (A100/H100) for auto-labeling | **Primary cloud offline teacher** (explicitly designed for trajectory & auto-label generation) |
| **NVIDIA Alpamayo-R1-10B** | [HF](https://huggingface.co/nvidia/Alpamayo-R1-10B) / [GitHub](https://github.com/NVlabs/alpamayo) | 10B Reasoning VLA (Chain-of-Causation) | **OpenMDW-1.1** (permissive open model weights) | **Yes** (4-bit / 8-bit quantization) | **Primary local RTX 3090 offline teacher** |
| **NVIDIA Cosmos** | [GitHub](https://github.com/NVIDIA/cosmos) | World Foundation Models (Predict/Transfer) | **NVIDIA Open Model License** (permissive) | Small variants (7B) in fp16/4-bit | Synthetic scenario augmentation / world-model simulation |
| **comma Springbok** | [openpilot repo](https://github.com/commaai/openpilot) / [Model Card](https://blog.comma.ai/1.0release-model-card/) | 375M ConvNeXt-XL | **MIT** | **Yes** (native openpilot format!) | **Zero-domain-gap teacher** (already emits exact 2580-d openpilot outputs) |
| **comma Scarab** | [openpilot repo](https://github.com/commaai/openpilot) | 34.3M FastViT-T12 | **MIT** | **Yes** (~2 GB VRAM) | **Student initialization & safety anchor** (runs natively on comma four) |
| **hustvl/Senna** | [GitHub](https://github.com/hustvl/senna) | VLM + E2E Planner (IJCV 2026) | **Apache-2.0** (code/weights; nuScenes-trained weights inherit NC data terms) | **Yes** (7B VLM in 4-bit) | Personal non-commercial teacher for complex urban reasoning |
| **OpenDriveLab UniAD / VAD / SparseDrive** | [UniAD](https://github.com/OpenDriveLab/UniAD) / [SparseDrive](https://github.com/swc-17/sparsedrive) | BEV / Sparse E2E Planners | **Apache-2.0** code; pretrained checkpoints trained on **nuScenes (CC BY-NC-SA 4.0)** | **Yes** | Personal non-commercial perception/planning teachers (multi-cam nuScenes setup) |
| **OpenDriveLab DriveLM** | [GitHub](https://github.com/OpenDriveLab/DriveLM) | Graph VQA VLM | **Apache-2.0** code; language data **CC BY-NC-SA 4.0** | **Yes** | Personal non-commercial scenario-labeling teacher |
| **SimLingo / UniDriveVLA** | [SimLingo](https://github.com/RenzKa/simlingo) / [UniDriveVLA](https://github.com/xiaomi-research/unidrivevla) | Driving VLA models | Research / open-source (check per-repo LICENSE before redistribution) | **Yes** (quantized) | Experimental VLA teacher evaluation |

> **Licensing Rule for Heliora:** For clean, unencumbered weights that can be freely used without non-commercial dataset taint, prioritize **comma Scarab/Springbok (MIT)** + **NVIDIA Alpamayo-R1-10B (OpenMDW-1.1)** + **NVIDIA Alpamayo 2 Super / Cosmos (NVIDIA Open Model License)** over **comma2k19 / commaVQ (MIT)** and **BDD100K (BSD-3)**. Models trained on nuScenes/Waymo are restricted to personal non-commercial research.

---

## 3. Public Driving Dataset Licence Inventory

| Dataset | Source / URL | Contents | License | Status for Heliora |
| --- | --- | --- | --- | --- |
| **comma2k19** | [GitHub](https://github.com/commaai/comma2k19) / [HF](https://huggingface.co/datasets/commaai/comma2k19) | 33h highway video + 20 Hz 3D ECEF poses + CAN | **MIT** | **ALLOWED (Primary dataset)** |
| **commaVQ** | [GitHub](https://github.com/commaai/commavq) / [HF](https://huggingface.co/datasets/commaai/commavq) | 100,000 min VQ-VAE driving tokens (128 tok/frame) | **MIT** | **ALLOWED (Temporal/world-model data)** |
| **comma Public Routes / CarSegments** | [commaai GitHub](https://github.com/commaai) | Public openpilot segments & steering logs | **MIT** | **ALLOWED** |
| **BDD100K** | [Berkeley BDD](https://bdd-data.berkeley.edu/) | 100k driving videos, 2D boxes/lanes/drivable area | **BSD 3-Clause** | **ALLOWED** (no 3D ego poses; useful with Alpamayo/Springbok offline auto-labels) |
| **nuScenes** | [Terms](https://www.nuscenes.org/terms-of-use) | 1,000 urban 6-cam + LiDAR scenes + 3D poses | **CC BY-NC-SA 4.0** | **NON-COMMERCIAL ONLY** (personal research OK; no commercial use) |
| **Argoverse 2** | [Terms](https://github.com/argoai/argoverse-api/blob/master/Argoverse-Terms_of_Use.txt) | 1,000 sensor scenes + 250k motion forecasting | **CC BY-NC-SA 4.0** | **NON-COMMERCIAL ONLY** |
| **Waymo Open Dataset** | [Terms](https://waymo.com/open/terms/) | ~1,950 multi-sensor scenes | **Waymo Non-Commercial License (Mar 2025)** | **SKIP for deployed weights** (strictly non-commercial research; forbids deployment) |
| **OpenDV-YouTube** | [GitHub](https://github.com/OpenDriveLab/DriveAGI/tree/main/opendv) | URL list + language captions (25h OpenDV-mini) | Code Apache-2.0; **YouTube ToS** (raw video not redistributed) | **SKIP for deployed weights** (research-only via user-downloaded URLs under YouTube ToS) |

---

## 3b. Multi-source public data

`training/data/sources.yaml` plus `training/data/adapters/` load comma, NVIDIA, Waymo, nuScenes/nuPlan, Argoverse 2, Lyft, ONCE, BDD100K, KITTI/KITTI-360, Cityscapes, Mapillary, OpenDV-YouTube, and CARLA/MetaDrive into one frame/trajectory format. Default sampling keeps only `deploy_ok` sources for shipped weights, up-weights safety-critical and Middle-East/RHT highway clips, and streams/subsamples to fit a 3090. Smoke test: `python -m training.data.smoke_sources`. See `training/data/SOURCES.md`.

## 4. Pipeline Layout

```
training/
├── config/default.yaml       # Hyperparameters, UAE traffic_convention [1,0], safety loss & gate thresholds
├── data/
│   ├── download_sample.py    # Downloads ~120 MB comma2k19 Example_1 (MIT) for smoke tests
│   ├── comma2k19.py          # Decodes video.hevc -> 6-ch YUV420 + 3D ECEF->ego 33-pt plan/action targets
│   └── commavq.py            # Loader for commaVQ (MIT) 128-token driving sequences
├── distill/
│   └── teachers.py           # Offline teacher label generator (Scarab consensus, Alpamayo-R1-10B/2-Super)
├── models/
│   └── scarab_policy.py      # Exact PyTorch Scarab policy heads (3.92M params), ONNX feature extractor, SafetyFirstLoss, in-place FP16 ONNX exporter
├── train.py                  # Mixed-precision (bf16/fp16) fine-tuning + teacher distillation CLI
├── evaluate.py               # Held-out ONNX vs stock evaluation (ADE, near-term lat MAE, p99 tail, actions)
├── export.py                 # Exports checkpoint -> valid Opset-20 ONNX + parity check + tinygrad compile
└── safety_gate.py            # Hard gate: blocks promotion unless ONNX, eval, and ./sim_suite.sh ALL pass
```

---

## 5. Windows + RTX 3090 (24 GB VRAM) Setup & Run Guide

### Step 1 — Setup WSL2 (Ubuntu 24.04) + CUDA + Python Environment
In **Windows PowerShell (Admin)** (one-time if WSL2 isn't installed):
```powershell
wsl --install -d Ubuntu-24.04
```
Inside **Ubuntu (WSL2)** with your NVIDIA Windows driver installed:
```bash
nvidia-smi  # verify RTX 3090 (24576 MiB) is visible
sudo apt update && sudo apt install -y ffmpeg git git-lfs
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env

git clone -b training/pipeline https://github.com/i-am-penguin/Heliora.git
cd Heliora
python3 lfs.py --exclude "*big_driving*,*dmonitoring*" pull   # pulls 67 MB driving_supercombo.onnx

uv venv --python 3.12 .venv-train && source .venv-train/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install onnxruntime-gpu onnx numpy scipy h5py pillow pyyaml tqdm
```
*(Prefer **conda**? Run `conda create -n heliora python=3.12 -y && conda activate heliora`, then the same two `pip install` lines.)*

### Step 2 — Download Public Data (MIT)
```bash
# Quick smoke test (~120 MB):
python -m training.data.download_sample --dest ~/heliora-data/comma2k19_sample

# Full comma2k19 (~10 GB per chunk, 10 chunks = ~100 GB total, MIT):
pip install huggingface_hub
huggingface-cli download commaai/comma2k19 --repo-type dataset --include "Chunk_1.zip" --local-dir ~/heliora-data/comma2k19
unzip ~/heliora-data/comma2k19/Chunk_1.zip -d ~/heliora-data/comma2k19/
```

### Step 3 — Extract Features + Optional Offline Teacher Labels
```bash
# 3a. Extract frozen Scarab features (cached to .npz; ~2 ms/frame on RTX 3090):
PYTHONPATH=. python -m training.train \
  --comma2k19-dir ~/heliora-data/comma2k19 \
  --max-frames 1200 --frame-stride 2 --epochs 1 --batch-size 128 \
  --output-dir ~/heliora-data/runs/init

# 3b. Generate offline teacher distillation pack (baseline consensus, or Alpamayo-R1-10B):
PYTHONPATH=. python -m training.distill.teachers \
  --teacher scarab-consensus \
  --feature-cache /workspace/heliora-data/feature_cache/features_c2k19_m1200_s2.npz \
  --output ~/heliora-data/runs/teacher_pack.npz
```
*(To use **NVIDIA Alpamayo-R1-10B** as an offline teacher on your RTX 3090: `pip install transformers accelerate bitsandbytes`, download `nvidia/Alpamayo-R1-10B`, run 4-bit inference over the segment frames, and pass predicted waypoints through `waypoints_to_openpilot_plan()` in `training/distill/teachers.py`.)*

### Step 4 — Fine-Tune & Distill on RTX 3090
```bash
PYTHONPATH=. python -m training.train \
  --comma2k19-dir ~/heliora-data/comma2k19 \
  --max-frames 1200 --frame-stride 2 --epochs 30 --batch-size 256 \
  --teacher-pack ~/heliora-data/runs/teacher_pack.npz \
  --output-dir ~/heliora-data/runs/rtx3090_v1
```

### Step 5 — Export, Evaluate, and Run the Safety Gate
```bash
# Export to ONNX + verify numerical parity with PyTorch:
PYTHONPATH=. python -m training.export \
  --checkpoint ~/heliora-data/runs/rtx3090_v1/best_policy.pt \
  --output-onnx ~/heliora-data/runs/rtx3090_v1/candidate_supercombo.onnx \
  --tag "heliora-rtx3090-v1"

# Evaluate against stock Scarab on held-out segments:
PYTHONPATH=. python -m training.evaluate \
  --candidate-onnx ~/heliora-data/runs/rtx3090_v1/candidate_supercombo.onnx \
  --comma2k19-dir ~/heliora-data/comma2k19 \
  --max-frames 1200 --frame-stride 4 --cuda \
  --output-json ~/heliora-data/runs/rtx3090_v1/eval_report.json

# Run hard Safety Gate (requires ./sim_suite.sh from sim/validation to pass!):
PYTHONPATH=. python -m training.safety_gate \
  --candidate-onnx ~/heliora-data/runs/rtx3090_v1/candidate_supercombo.onnx \
  --eval-json ~/heliora-data/runs/rtx3090_v1/eval_report.json \
  --sim-suite ./sim_suite.sh \
  --branch training/pipeline \
  --promote-to openpilot/selfdrive/modeld/models/driving_supercombo.onnx
```

### Step 6 — Compile for Comma Four (tinygrad)
Once promoted by `safety_gate.py`, compile natively on comma four (or cross-compile with `tinygrad_repo` initialized):
```bash
git submodule update --init --depth 1 tinygrad_repo
PYTHONPATH=. python -m training.export \
  --checkpoint ~/heliora-data/runs/rtx3090_v1/best_policy.pt \
  --output-onnx openpilot/selfdrive/modeld/models/driving_supercombo.onnx \
  --compile-target comma_arm64 \
  --output-safetensors openpilot/selfdrive/modeld/models/driving_tinygrad.safetensors
```

### Estimated Wall-Clock Times on RTX 3090 (24 GB VRAM)
- **Feature extraction (1 chunk of comma2k19, ~200 segments / ~120k frames @ stride 2):** ~15–25 min (bottlenecked by `ffmpeg` HEVC decode; ONNX GPU inference is ~2 ms/frame).
- **Offline teacher labeling with Alpamayo-R1-10B (4-bit on RTX 3090, 1 Hz keyframes = ~12k frames):** ~1.5–3 hours.
- **Student policy distillation/fine-tuning (30 epochs, batch 256, bf16 AMP, ~2–4 GB VRAM):** ~3–8 minutes per chunk (~30–60 min across all 10 chunks of comma2k19).
- **Held-out eval + ONNX export:** ~2–5 minutes.

---

## Public driving-data downloader (`tools/data/`)

`tools/data/download_all.py` downloads every public driving dataset in
`tools/data/datasets.yaml` (comma2k19, commaVQ, NVIDIA PhysicalAI-AV, OpenDV-YouTube via
yt-dlp, Argoverse 2, nuScenes, nuPlan, Waymo, BDD100K and Lyft via Kaggle, Mapillary Vistas
and MTSD, KITTI, Cityscapes, GTSRB, ONCE, ZOD, PandaSet, A2D2 and more) with no manual steps.
Downloads resume after interruptions and are checksum-verified where the source publishes a checksum.

```bash
python tools/data/download_all.py --dry-run --include-optional   # plan and access check
python tools/data/download_all.py --only comma2k19,commavq --max-gb 150
```

On the Windows RTX 3090 PC use `.\tools\data\download_all.ps1` with the same flags.
Credentials come from `HF_TOKEN` / `~/.cache/huggingface/token`, `~/.kaggle/kaggle.json`,
and optionally `NUSCENES_USER`/`NUSCENES_PASS` and `CITYSCAPES_USER`/`CITYSCAPES_PASS`.
Details: [`tools/data/README.md`](../tools/data/README.md).
