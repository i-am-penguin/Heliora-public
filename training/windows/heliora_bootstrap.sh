#!/usr/bin/env bash
# Heliora one-click training bootstrap (runs inside WSL2 Ubuntu, launched by training/windows/heliora_train.ps1).
# Resumable: every finished stage writes a marker in $WORK/state; re-running skips finished stages.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="${HELIORA_WORK:-$HOME/heliora-data}"
CHUNKS="${HELIORA_CHUNKS:-all}"          # all | 1..10
SMOKE="${HELIORA_SMOKE:-0}"             # 1 = tiny CPU smoke run on the comma2k19 sample
TESLACAM="${HELIORA_TESLACAM_DIR:-}"    # TODO path param: TeslaCam footage folder (used once training/teslacam lands)
ALPAMAYO="${HELIORA_ALPAMAYO:-1}"       # 0 = skip Alpamayo teacher, use consensus teacher
EPOCHS="${HELIORA_EPOCHS:-30}"
BRANCH="${HELIORA_BRANCH:-training/pipeline}"

STATE="$WORK/state"; LOGS="$WORK/logs"; RUN="$WORK/runs/heliora"
mkdir -p "$STATE" "$LOGS" "$RUN" "$WORK/comma2k19" "$WORK/feature_cache"
LOG="$LOGS/heliora_train_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
ln -sfn "$LOG" "$LOGS/latest.log"

T0=$(date +%s)
stage() { echo; echo "=================================================================="; echo "[$(date '+%H:%M:%S')] $*  (elapsed $(( ($(date +%s)-T0)/60 )) min)"; echo "=================================================================="; }
done_stage() { [ -f "$STATE/$1.done" ]; }
mark() { touch "$STATE/$1.done"; }
fail() { echo "ERROR: $*"; echo "Log: $LOG"; exit 1; }

echo "Heliora training bootstrap | repo=$REPO | work=$WORK | chunks=$CHUNKS | smoke=$SMOKE | log=$LOG"
cd "$REPO" || fail "cannot cd to repo"

if [ "$SMOKE" = "1" ]; then
  MAX_FRAMES=160; STRIDE=4; EPOCHS=8; ALPAMAYO=0
else
  MAX_FRAMES="${HELIORA_MAX_FRAMES:-1200}"; STRIDE="${HELIORA_FRAME_STRIDE:-2}"
fi

# ---------------------------------------------------------------- 1. system deps + python env
stage "[1/10] System packages and Python environment"
if ! done_stage 01_env; then
  NEED=""
  for c in ffmpeg ffprobe unzip git curl; do command -v "$c" >/dev/null || NEED=1; done
  if [ -n "$NEED" ]; then
    sudo apt-get update -y && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y ffmpeg unzip git curl ca-certificates python3-venv \
      || fail "apt install failed"
  fi
  if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh || fail "uv install failed"
  fi
  export PATH="$HOME/.local/bin:$PATH"
  VENV="$WORK/venv"
  [ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV" || fail "venv creation failed"
  if [ "$SMOKE" = "1" ] || ! command -v nvidia-smi >/dev/null; then
    uv pip install --python "$VENV/bin/python" torch --index-url https://download.pytorch.org/whl/cpu || fail "torch install failed"
    uv pip install --python "$VENV/bin/python" onnxruntime || true
  else
    uv pip install --python "$VENV/bin/python" torch --index-url https://download.pytorch.org/whl/cu124 || fail "CUDA torch install failed"
    uv pip install --python "$VENV/bin/python" onnxruntime-gpu || uv pip install --python "$VENV/bin/python" onnxruntime || true
  fi
  uv pip install --python "$VENV/bin/python" onnx numpy scipy h5py pillow pyyaml tqdm huggingface_hub || fail "pip deps failed"
  mark 01_env
fi
export PATH="$HOME/.local/bin:$PATH"
PY="$WORK/venv/bin/python"
export PYTHONPATH="$REPO"
"$PY" -c "import torch; print('torch', torch.__version__, 'CUDA available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv 2>/dev/null || echo "(no nvidia-smi in WSL)"

# ---------------------------------------------------------------- 2. model weights
stage "[2/10] Pull shipped driving model (driving_supercombo.onnx) via openpilot lfs.py"
MODEL="$REPO/openpilot/selfdrive/modeld/models/driving_supercombo.onnx"
if [ "$(stat -c %s "$MODEL" 2>/dev/null || echo 0)" -lt 1000000 ]; then
  python3 "$REPO/lfs.py" --exclude "*big_driving*,*dmonitoring*" pull || fail "lfs pull failed"
fi
[ "$(stat -c %s "$MODEL")" -gt 1000000 ] || fail "driving_supercombo.onnx still a pointer"
ls -lh "$MODEL"

# ---------------------------------------------------------------- 3. data
stage "[3/10] Download comma2k19 (MIT) chunks: $CHUNKS"
DATA="$WORK/comma2k19"
if [ "$SMOKE" = "1" ]; then
  "$PY" -m training.data.download_sample --dest "$WORK/comma2k19_sample" || fail "sample download failed"
  DATA="$WORK/comma2k19_sample"
else
  if [ "$CHUNKS" = "all" ]; then
    LIST=$(seq 1 10)
  else
    LIST=$(seq 1 "$CHUNKS")
  fi
  for i in $LIST; do
    if done_stage "03_chunk_$i"; then echo "chunk $i already extracted"; continue; fi
    echo "--- chunk $i ---"
    AVAIL_GB=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc '0-9')
    echo "free disk: ${AVAIL_GB} GB"
    [ "$AVAIL_GB" -ge 25 ] || fail "need >= 25 GB free disk for chunk $i (have ${AVAIL_GB} GB)"
    "$PY" -c "from huggingface_hub import hf_hub_download; hf_hub_download('commaai/comma2k19', 'raw_data/Chunk_$i.zip', repo_type='dataset', local_dir='$WORK/dl')" \
      || fail "download of Chunk_$i.zip failed"
    ZIP="$WORK/dl/raw_data/Chunk_$i.zip"
    [ -f "$ZIP" ] || ZIP=$(find "$WORK/dl" -name "Chunk_$i.zip" | head -1)
    unzip -q -o "$ZIP" -d "$DATA" || fail "unzip Chunk_$i failed"
    rm -f "$ZIP"
    mark "03_chunk_$i"
  done
fi
echo "segments found: $(find -L "$DATA" -name video.hevc | wc -l)"

# ---------------------------------------------------------------- 4. TeslaCam hook
stage "[4/10] TeslaCam footage hook"
EXTRA_ARGS=()
if [ -n "$TESLACAM" ]; then
  "$PY" -m training.data.teslacam_hook --teslacam-dir "$TESLACAM" --out-dir "$WORK/teslacam_segments" --report "$RUN/teslacam_status.json" || true
  if [ -d "$WORK/teslacam_segments" ] && [ -n "$(find "$WORK/teslacam_segments" -name video.hevc 2>/dev/null | head -1)" ]; then
    EXTRA_ARGS=(--extra-data-dir "$WORK/teslacam_segments")
  fi
else
  echo "No TeslaCam folder given (HELIORA_TESLACAM_DIR). Skipping."
fi

# ---------------------------------------------------------------- 5. features
stage "[5/10] Extract frozen Scarab features + ground-truth targets"
export HELIORA_CACHE_DIR="$WORK/feature_cache"
"$PY" -m training.train --comma2k19-dir "$DATA" --max-frames "$MAX_FRAMES" --frame-stride "$STRIDE" \
  --epochs 0 --output-dir "$RUN/extract" "${EXTRA_ARGS[@]}" || fail "feature extraction failed"
CACHE=$(ls -t "$WORK/feature_cache"/features_*.npz 2>/dev/null | head -1)
[ -n "$CACHE" ] || fail "feature cache not found"
echo "feature cache: $CACHE"

# ---------------------------------------------------------------- 6. teacher
stage "[6/10] Offline teacher labeling (Alpamayo-R1-10B 4-bit, fallback: consensus teacher)"
TEACHER="$RUN/teacher_pack.npz"
if ! done_stage 06_teacher; then
  TEACHER_OK=0
  if [ "$ALPAMAYO" = "1" ] && "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9')
    if [ -n "$FREE_MB" ] && [ "$FREE_MB" -lt 10000 ]; then
      echo "Only ${FREE_MB} MB VRAM free (<10 GB): skipping Alpamayo."
    else
      AVENV="$WORK/venv-alpamayo"
      if [ ! -f "$STATE/alpamayo_env.done" ]; then
        if [ ! -d "$WORK/alpamayo" ]; then git clone --depth 1 https://github.com/NVlabs/alpamayo.git "$WORK/alpamayo" || true; fi
        uv venv --python 3.12 "$AVENV" || true
        uv pip install --python "$AVENV/bin/python" torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128 || true
        uv pip install --python "$AVENV/bin/python" "transformers==4.57.1" accelerate bitsandbytes einops hydra-core scipy pillow \
          "physical_ai_av>=0.2.0" colorlog huggingface_hub opencv-python-headless || true
        uv pip install --python "$AVENV/bin/python" flash-attn --no-build-isolation || echo "flash-attn wheel unavailable; trying without"
        uv pip install --python "$AVENV/bin/python" --no-deps -e "$WORK/alpamayo" || true
        touch "$STATE/alpamayo_env.done"
      fi
      if PYTHONPATH="$REPO:$WORK/alpamayo/src" "$AVENV/bin/python" -m training.distill.alpamayo_teacher \
          --feature-cache "$CACHE" --comma2k19-dir "$DATA" --max-frames "$MAX_FRAMES" --frame-stride "$STRIDE" \
          --keyframe-stride "${HELIORA_TEACHER_STRIDE:-50}" --output "$TEACHER" "${EXTRA_ARGS[@]}"; then
        TEACHER_OK=1
      else
        echo "Alpamayo teacher unavailable (exit $?). Falling back to consensus teacher."
      fi
    fi
  else
    echo "Alpamayo disabled or no CUDA GPU. Using consensus teacher."
  fi
  if [ "$TEACHER_OK" != "1" ]; then
    "$PY" -m training.distill.teachers --teacher scarab-consensus --feature-cache "$CACHE" --output "$TEACHER" || fail "consensus teacher failed"
  fi
  mark 06_teacher
fi
"$PY" -c "import numpy as np; d=np.load('$TEACHER'); print('teacher:', d['teacher_name'], 'frames:', len(d['teacher_confidence']))"

# ---------------------------------------------------------------- 7. train
stage "[7/10] Fine-tune + distill Scarab policy heads ($EPOCHS epochs)"
if ! done_stage 07_train; then
  "$PY" -m training.train --comma2k19-dir "$DATA" --max-frames "$MAX_FRAMES" --frame-stride "$STRIDE" \
    --epochs "$EPOCHS" --batch-size "${HELIORA_BATCH:-256}" --teacher-pack "$TEACHER" --output-dir "$RUN" "${EXTRA_ARGS[@]}" \
    || fail "training failed"
  mark 07_train
fi

# ---------------------------------------------------------------- 8. export + evaluate
stage "[8/10] Export candidate ONNX and evaluate vs stock on held-out data"
CAND="$RUN/candidate_supercombo.onnx"
"$PY" -m training.export --checkpoint "$RUN/best_policy.pt" --output-onnx "$CAND" --tag "heliora-3090" || fail "export failed"
CUDA_ARGS=()
if "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  CUDA_ARGS=(--cuda)
fi
"$PY" -m training.evaluate --candidate-onnx "$CAND" --comma2k19-dir "$DATA" --max-frames "$MAX_FRAMES" \
  --frame-stride "$STRIDE" --output-json "$RUN/eval_report.json" "${CUDA_ARGS[@]}" "${EXTRA_ARGS[@]}" || fail "evaluation failed"

# ---------------------------------------------------------------- 9. safety gate
stage "[9/10] Safety gate (held-out eval + sim suite no-regression vs master)"
GATE_RC=0
"$PY" -m training.safety_gate --candidate-onnx "$CAND" --eval-json "$RUN/eval_report.json" \
  --sim-suite "$REPO/sim_suite.sh" --branch "$BRANCH" --baseline-branch master \
  --promote-to "$RUN/approved/driving_supercombo.onnx" --verdict-json "$RUN/gate_verdict.json" || GATE_RC=$?

# ---------------------------------------------------------------- 10. compile + report
stage "[10/10] Compile check and summary report"
COMPILED="not attempted"
if [ "$GATE_RC" = "0" ] && [ -f "$RUN/approved/driving_supercombo.onnx" ]; then
  if [ ! -f "$REPO/tinygrad_repo/examples/openpilot/compile_onnx.py" ]; then
    git -C "$REPO" submodule update --init --depth 1 tinygrad_repo || true
  fi
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y llvm-dev >/dev/null 2>&1 || true
  if "$PY" -m training.export --checkpoint "$RUN/best_policy.pt" --output-onnx "$RUN/approved/driving_supercombo.onnx" \
       --compile-target cpu --output-safetensors "$RUN/approved/driving_tinygrad_cpu_check.safetensors"; then
    COMPILED="tinygrad compile check passed; the comma four compiles the ONNX itself on first boot"
  else
    COMPILED="compile check skipped/failed on this PC; the comma four compiles driving_supercombo.onnx on first boot"
  fi
fi

"$PY" - "$RUN" "$GATE_RC" "$COMPILED" "$LOG" <<'EOF'
import json, sys, time
from pathlib import Path
run, rc, compiled, log = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
ev = json.loads((run / "eval_report.json").read_text())
gv = json.loads((run / "gate_verdict.json").read_text()) if (run / "gate_verdict.json").exists() else {}
tm = json.loads((run / "train_metrics.json").read_text()) if (run / "train_metrics.json").exists() else {}
tc = json.loads((run / "teslacam_status.json").read_text()) if (run / "teslacam_status.json").exists() else None
approved = (run / "approved" / "driving_supercombo.onnx").exists() and rc == 0
L = ["# Heliora training summary", "", f"- Finished: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
     f"- Safety gate: {'PASSED - model approved' if approved else 'BLOCKED - model NOT approved'}",
     f"- Teacher: {tm.get('teacher_name', 'n/a')}", f"- Compile: {compiled}", f"- Log: {log}", ""]
if approved:
    L += [f"Approved model: {run / 'approved' / 'driving_supercombo.onnx'}",
          "This ONNX replaces openpilot/selfdrive/modeld/models/driving_supercombo.onnx in the build for the comma four.", ""]
L += ["## Held-out evaluation (candidate vs stock)", "", "| Metric | Stock | Candidate | Delta |", "|---|---:|---:|---:|"]
for k, v in ev["delta_candidate_minus_stock"].items():
    L.append(f"| {k} | {ev['stock'][k]:.4f} | {ev['candidate'][k]:.4f} | {v:+.4f} |")
L += ["", "## Gate verdict", "", "~~~json", json.dumps(gv, indent=2), "~~~"]
if tc:
    L += ["", "## TeslaCam", "", "~~~json", json.dumps(tc, indent=2), "~~~"]
(run / "SUMMARY.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
EOF

echo
if [ "$GATE_RC" = "0" ]; then
  echo "DONE: safety gate PASSED. Approved model + report in $RUN/approved and $RUN/SUMMARY.md"
else
  echo "DONE: safety gate BLOCKED the candidate (exit $GATE_RC). Stock model stays. See $RUN/SUMMARY.md"
fi
exit "$GATE_RC"
