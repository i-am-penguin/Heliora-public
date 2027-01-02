# CARLA on the RTX 3090 (Windows)

This package is for the owner's RTX 3090 Windows PC. It was prepared on a CPU-only machine and was **not** run on the PC.

CARLA 0.9.15 (MIT) renders towns, pedestrians, traffic lights, night and weather. It needs a GPU. This box has none, so CARLA was not used for the scorecard numbers. Those numbers come from the CPU suites in `tools/heliora_sim`, plus a headless MetaDrive smoke test that renders camera frames but does **not** drive Heliora.

Do not start this while Ajax or the local coding agent is using the GPU. Do not change drivers, BIOS or Windows settings.

## What to install

1. CARLA 0.9.15 for Windows, from the official release:
   https://github.com/carla-simulator/carla/releases/tag/0.9.15
   The Windows zip is several GB. Keep it on the PC. Do not upload drive footage anywhere.
2. Python 3.8–3.12 with the matching `carla` client wheel, inside a private folder such as `C:\Heliora-data\carla-3090`.

## One command

From the Heliora checkout, in PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\carla_3090\run_carla_scorecard_3090.ps1 -CarlaRoot C:\Heliora-data\carla-3090\CARLA_0.9.15
```

The script prints progress. It checks for an NVIDIA GPU, starts `CarlaUE4.exe` offscreen if it is not already running, waits for port 2000, then runs the short scenario list in `scenarios.json` through `tools/heliora_sim/gpu_harness/carla_runner.py` when that client imports. If the CARLA Python client is missing, it stops and says so. It does not install system packages.

## Scenarios

`scenarios.json` lists the FSD features CARLA can show and the CPU suites cannot render: traffic lights at night, pedestrians crossing, roundabout entry, rain and glare, and a blocked lane where evasive steering would be required. Evasive steering is not implemented, so that scenario is expected to fail until it exists.

Results go to `C:\Heliora-data\carla-3090\results\`. Footage stays on the PC.
