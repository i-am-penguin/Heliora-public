# Heliora public driving-data downloader - Windows wrapper (RTX 3090 PC).
# Right-click -> "Run with PowerShell", or from a PowerShell window:
#   .\download_all.ps1 --dry-run
#   .\download_all.ps1 --only comma2k19,argoverse2 --max-gb 200
#   .\download_all.ps1 --root D:\heliora-data
# All arguments are passed straight to download_all.py.
# Credentials are read from the environment (HF_TOKEN, KAGGLE_USERNAME/KAGGLE_KEY,
# NUSCENES_USER/NUSCENES_PASS, CITYSCAPES_USER/CITYSCAPES_PASS) or from
# %USERPROFILE%\.cache\huggingface\token and %USERPROFILE%\.kaggle\kaggle.json.
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Script = Join-Path $Here "download_all.py"

# Find a Python 3 interpreter
$Py = $null
foreach ($cand in @(@("py", "-3"), @("python"), @("python3"))) {
  try {
    $exe = $cand[0]
    $pre = @()
    if ($cand.Count -gt 1) { $pre = $cand[1..($cand.Count - 1)] }
    & $exe @pre -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" 2>$null
    if ($LASTEXITCODE -eq 0) { $Py = @{ Exe = $exe; Pre = $pre }; break }
  } catch {}
}
if ($null -eq $Py) {
  Write-Host "Python 3.9+ not found. Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run this again." -ForegroundColor Yellow
  exit 1
}

# Make sure the Python dependencies are present
& $Py.Exe @($Py.Pre) -c "import requests, yaml" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "Installing Python dependencies (requests, pyyaml, gdown, yt-dlp)..." -ForegroundColor Cyan
  & $Py.Exe @($Py.Pre) -m pip install --user -r (Join-Path $Here "requirements.txt")
}

& $Py.Exe @($Py.Pre) $Script @args
exit $LASTEXITCODE
