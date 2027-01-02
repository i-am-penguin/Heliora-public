<#
.SYNOPSIS
  Start CARLA on the RTX 3090 and run the short FSD scorecard scenarios.
.DESCRIPTION
  Prints progress. Does not change drivers, BIOS or Windows settings.
  Does not run if no NVIDIA GPU is visible.
#>
param(
  [string]$CarlaRoot = "C:\Heliora-data\carla-3090\CARLA_0.9.15",
  [string]$OutDir = "C:\Heliora-data\carla-3090\results",
  [int]$Port = 2000
)

$ErrorActionPreference = "Stop"
function Step($n, $msg) { Write-Host ("[{0}] {1}" -f $n, $msg) }

Step 1 "Checking for an NVIDIA GPU..."
$gpu = & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null
if (-not $gpu) {
  Write-Error "No NVIDIA GPU reported by nvidia-smi. CARLA needs the RTX 3090."
  exit 2
}
Write-Host ("    GPU: {0}" -f $gpu)

Step 2 "Checking CARLA at $CarlaRoot ..."
$exe = Join-Path $CarlaRoot "CarlaUE4.exe"
if (-not (Test-Path $exe)) {
  Write-Error "CarlaUE4.exe not found. Download CARLA 0.9.15 for Windows from https://github.com/carla-simulator/carla/releases/tag/0.9.15 and unpack it to $CarlaRoot."
  exit 2
}

Step 3 "Starting CARLA offscreen if port $Port is closed..."
$open = $false
try {
  $client = New-Object System.Net.Sockets.TcpClient
  $client.Connect("127.0.0.1", $Port)
  $open = $client.Connected
  $client.Close()
} catch { $open = $false }

if (-not $open) {
  Start-Process -FilePath $exe -ArgumentList "-RenderOffScreen", "-carla-rpc-port=$Port", "-quality-level=Low" | Out-Null
  $deadline = (Get-Date).AddMinutes(3)
  while ((Get-Date) -lt $deadline) {
    try {
      $client = New-Object System.Net.Sockets.TcpClient
      $client.Connect("127.0.0.1", $Port)
      if ($client.Connected) { $open = $true; $client.Close(); break }
    } catch {}
    Write-Host "    waiting for CARLA..."
    Start-Sleep -Seconds 5
  }
}
if (-not $open) {
  Write-Error "CARLA did not open port $Port within 3 minutes."
  exit 3
}
Write-Host "    CARLA is listening on $Port"

Step 4 "Checking the CARLA Python client..."
$repo = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
$py = Join-Path $CarlaRoot "PythonAPI\carla"
python -c "import carla; print('carla client', carla.__file__)" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Error "The carla Python client is not installed in this Python. Install the wheel that matches CARLA 0.9.15, then rerun."
  exit 4
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Step 5 "Running scorecard CARLA scenarios..."
$env:PYTHONPATH = "$repo;$repo\opendbc_repo;$repo\msgq_repo"
python (Join-Path $PSScriptRoot "run_carla_scenarios.py") --host 127.0.0.1 --port $Port --out $OutDir
$code = $LASTEXITCODE
Step 6 "Done. Results: $OutDir (exit $code)"
exit $code
