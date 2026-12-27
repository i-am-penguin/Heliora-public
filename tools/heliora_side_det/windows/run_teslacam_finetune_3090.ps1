# One-command owner TeslaCam pseudo-label + YOLOX-Nano fine-tune on Windows + RTX 3090.
# Usage:
#   powershell -ExecutionPolicy Bypass -File tools\heliora_side_det\windows\run_teslacam_finetune_3090.ps1 -TeslaCam E:\TeslaCam
param(
  [string]$TeslaCam = "E:\TeslaCam",
  [string]$OutDir = "$PSScriptRoot\..\..\..\..\heliora_teslacam_run",
  [string]$YoloxRoot = "$env:USERPROFILE\YOLOX",
  [string]$Ckpt = "$env:USERPROFILE\YOLOX\yolox_nano.pth",
  [int]$Epochs = 8,
  [int]$Batch = 8
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
$Python = if (Test-Path "$RepoRoot\.venv\Scripts\python.exe") { "$RepoRoot\.venv\Scripts\python.exe" } else { "python" }

Write-Host "Repo: $RepoRoot"
Write-Host "TeslaCam: $TeslaCam"
Write-Host "Out: $OutDir"

if (-not (Test-Path $YoloxRoot)) {
  git clone --depth 1 https://github.com/Megvii-BaseDetection/YOLOX.git $YoloxRoot
}
if (-not (Test-Path $Ckpt)) {
  Invoke-WebRequest -Uri "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth" -OutFile $Ckpt
}

& $Python -m pip install --upgrade pip
& $Python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
& $Python -m pip install transformers accelerate opencv-python-headless pillow numpy loguru tabulate tqdm pycocotools onnx onnxruntime

$env:PYTHONPATH = "$RepoRoot;$RepoRoot\opendbc_repo;$YoloxRoot"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

& $Python "$RepoRoot\tools\heliora_side_det\pseudo_label.py" `
  --teslacam $TeslaCam `
  --out $OutDir `
  --finetune `
  --ckpt $Ckpt `
  --yolox-root $YoloxRoot `
  --epochs $Epochs `
  --batch $Batch `
  --device cuda `
  --out-ckpt "$OutDir\heliora_yolox_nano_owner.pth"

& $Python "$RepoRoot\tools\heliora_side_det\export_finetuned.py" `
  --ckpt "$OutDir\heliora_yolox_nano_owner.pth" `
  --yolox-root $YoloxRoot `
  --out "$OutDir\heliora_yolox_nano_owner.onnx"

Write-Host "Done. Deploy $OutDir\heliora_yolox_nano_owner.onnx to the tap-box after a real-set recall check."
