<#
.SYNOPSIS
  One-command Windows/WSL2 launcher for the Heliora RTX 3090 Vision-in-the-Loop Simulator.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\windows\run_heliora_sim_3090.ps1
  powershell -ExecutionPolicy Bypass -File scripts\windows\run_heliora_sim_3090.ps1 -Branch integration -Count 1000 -Backend metadrive -Multicam -Resume
#>
param(
  [string]$Branch = "integration",
  [int]$Count = 1000,
  [ValidateSet("auto", "metadrive", "carla", "controls")]
  [string]$Backend = "auto",
  [switch]$Multicam,
  [switch]$Resume,
  [string]$CompareBaseline = "",
  [string]$WslDistro = "Ubuntu",
  [string]$RepoUrl = "https://github.com/i-am-penguin/Heliora.git"
)

$ErrorActionPreference = "Stop"
Write-Host "=== Heliora Full Scenario Simulator (RTX 3090 / WSL2) ===" -ForegroundColor Cyan

if (-not (Get-Command wsl -ErrorAction SilentlyContinue)) {
  Write-Error "WSL2 is not installed. Run 'wsl --install -d Ubuntu' in an elevated PowerShell and reboot."
  exit 1
}

Write-Host "[1/3] Checking RTX 3090 GPU passthrough in WSL2 ($WslDistro)..." -ForegroundColor Yellow
wsl -d $WslDistro -- bash -lc "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Warning "nvidia-smi failed inside WSL2. Install the latest Windows NVIDIA Game Ready/Studio driver for WSL2 CUDA, or run with -Backend controls."
}

$extraFlags = @("--count", "$Count", "--backend", "$Backend")
if ($Multicam) { $extraFlags += "--multicam" }
if ($Resume)   { $extraFlags += "--resume" }
$flagStr = ($extraFlags -join " ")

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoWin = Resolve-Path (Join-Path $scriptDir "..\..")
$repoWsl = (wsl -d $WslDistro -- wslpath -a ($repoWin.Path -replace '\\', '/')).Trim()

Write-Host "[2/3] Bootstrapping WSL2 sim environment and running $Count scenarios on branch '$Branch'..." -ForegroundColor Yellow
$wslCmd = "chmod +x '$repoWsl/scripts/windows/setup_wsl_sim_3090.sh' && '$repoWsl/scripts/windows/setup_wsl_sim_3090.sh' '$Branch' '$CompareBaseline' $flagStr"
wsl -d $WslDistro -- bash -lc $wslCmd

$slug = $Branch -replace '/', '__'
$htmlReport = Join-Path $repoWin.Path "sim_reports_full\${slug}_report.html"
if (Test-Path $htmlReport) {
  Write-Host "[3/3] Opening HTML report: $htmlReport" -ForegroundColor Green
  Start-Process $htmlReport
} else {
  Write-Host "[3/3] Done! Check sim_reports_full/ for JSON, Markdown, and HTML reports." -ForegroundColor Green
}
