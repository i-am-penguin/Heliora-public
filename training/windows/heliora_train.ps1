# Heliora one-click training for Windows + RTX 3090.
# Right-click this file -> "Run with PowerShell".
# Optional (from a PowerShell window):
#   .\heliora_train.ps1 -Chunks 2                 # use only comma2k19 chunks 1..2 (default: all 10)
#   .\heliora_train.ps1 -TeslaCamDir "E:\TeslaCam" # TODO path param: TeslaCam footage (used once training/teslacam lands)
#   .\heliora_train.ps1 -Smoke                    # tiny CPU smoke test
#   .\heliora_train.ps1 -Fresh                    # forget finished stages and start over
param(
  [string]$Chunks = "all",
  [string]$TeslaCamDir = "",
  [switch]$Smoke,
  [switch]$Fresh,
  [switch]$NoAlpamayo
)
$ErrorActionPreference = "Stop"
$Distro = "Ubuntu-24.04"
$RepoWin = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

function Say($m) { Write-Host ""; Write-Host "==> $m" -ForegroundColor Cyan }

# 1. Make sure WSL + Ubuntu 24.04 exist
$distros = @()
try { $distros = (wsl.exe -l -q) -replace "`0", "" | ForEach-Object { $_.Trim() } | Where-Object { $_ } } catch {}
if ($distros -notcontains $Distro) {
  Say "WSL2 / $Distro not found. Installing (Windows may ask for admin approval)..."
  Start-Process -Verb RunAs -Wait -FilePath "wsl.exe" -ArgumentList "--install", "-d", $Distro
  Write-Host ""
  Write-Host "If Windows asks to restart, restart, open Ubuntu once to create your Linux user," -ForegroundColor Yellow
  Write-Host "then right-click heliora_train.ps1 -> Run with PowerShell again." -ForegroundColor Yellow
  Read-Host "Press Enter to close"
  exit 0
}

# 2. Windows path -> WSL path
function ToWslPath([string]$p) {
  $full = (Resolve-Path $p).Path
  $drive = $full.Substring(0, 1).ToLower()
  return "/mnt/$drive" + ($full.Substring(2) -replace "\\", "/")
}
$RepoWsl = ToWslPath $RepoWin
$TeslaWsl = ""
if ($TeslaCamDir -ne "") {
  if (Test-Path $TeslaCamDir) { $TeslaWsl = ToWslPath $TeslaCamDir } else { Write-Host "TeslaCam folder not found: $TeslaCamDir" -ForegroundColor Yellow }
}

Say "Repo: $RepoWin  ->  $RepoWsl"
Say "Starting training inside $Distro. Safe to re-run after an interruption; finished steps are skipped."

$smokeVal = if ($Smoke) { "1" } else { "0" }
$alpVal = if ($NoAlpamayo) { "0" } else { "1" }
$freshCmd = if ($Fresh) { "rm -rf ~/heliora-data/state;" } else { "" }

$cmd = "$freshCmd cd '$RepoWsl' && sed -i 's/\r$//' training/windows/heliora_bootstrap.sh && " +
       "HELIORA_CHUNKS='$Chunks' HELIORA_SMOKE='$smokeVal' HELIORA_ALPAMAYO='$alpVal' HELIORA_TESLACAM_DIR='$TeslaWsl' " +
       "bash training/windows/heliora_bootstrap.sh"
wsl.exe -d $Distro -- bash -lc $cmd
$rc = $LASTEXITCODE

Write-Host ""
if ($rc -eq 0) {
  Write-Host "Heliora: safety gate PASSED. Approved model and SUMMARY.md are in WSL: ~/heliora-data/runs/heliora/" -ForegroundColor Green
} else {
  Write-Host "Heliora: finished with exit code $rc (gate blocked, or a step failed). See ~/heliora-data/logs/latest.log in WSL." -ForegroundColor Yellow
}
# Copy results to Windows next to the repo for convenience
$outWin = Join-Path $RepoWin "heliora_results"
New-Item -ItemType Directory -Force -Path $outWin | Out-Null
wsl.exe -d $Distro -- bash -lc "cp -r ~/heliora-data/runs/heliora/. '$(ToWslPath $outWin)/' 2>/dev/null; cp ~/heliora-data/logs/latest.log '$(ToWslPath $outWin)/' 2>/dev/null; true"
Write-Host "Results copied to: $outWin"
Read-Host "Press Enter to close"
exit $rc
