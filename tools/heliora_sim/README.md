# Heliora Full-Coverage Simulation Suite (`sim/full`)

End-to-end simulation & validation framework for **2026 Tesla Model Y Juniper AWD (HW4, UAE)** on **comma four**.

## What Is Included

1. **RTX 3090 GPU Vision-in-the-Loop Harness** (`tools/heliora_sim/gpu_harness/`):
   - **MetaDrive backend** (`metadrive_runner.py`): extends openpilot's native `tools/sim` MetaDrive bridge to run the **real `modeld` vision model** + `calibrationd` + `controlsd` + `selfdrived` with dual comma cameras (`rgb_road` + `rgb_wide`) on CUDA, configurable mount pitch/yaw/roll/lateral offset, and real-time UAE visual augmentation (sand haze, sandstorm, night, dawn/sunset glare, desert fog, worn lane markings).
   - **Optional Tesla HW4 multi-camera rig** (`--multicam`): renders 5 extra Tesla side/rear cameras (`tesla_left_repeater`, `tesla_right_repeater`, `tesla_left_pillar`, `tesla_right_pillar`, `tesla_rear`) and publishes side-camera metadata/tracks for `feature/multicam`.
   - **Optional CARLA 0.9.15+ backend** (`carla_runner.py`): photorealistic towns, pedestrians, construction cones, UAE weather parameters, and the same multi-camera VisionIPC bridge.
   - **CPU 100 Hz Controls-Level Fallback** (`backend.py`): runs any generated scenario using the real openpilot + opendbc Tesla Model Y control stack on headless CPU boxes (1,000+ scenarios in under a minute).

2. **Procedural Scenario Generator + OpenSCENARIO Importer**:
   - `generator.py`: generates thousands of deterministic, stratified scenarios across **12 families** (UAE 5–6 lane highways with gantries, curves/S-curves/ramps, roundabouts, adjacent crowding/trucks, aggressive cut-ins, stalled cars & lead hard braking, urban pedestrians, construction zones, sand/haze/night/glare, worn lane markings, mount tilt/offset sweeps, and compound multi-stressor edge cases).
   - `openscenario.py`: pure-Python ASAM OpenSCENARIO 1.0/1.1/1.2 (`.xosc`) importer with 3 UAE sample scenarios in `xosc_samples/` and public library licence notes in `LICENSES_SCENARIOS.md`.

3. **Resumable Batch Runner & Reports** (`batch_runner.py`, `report_html.py`, `sim_full.sh`):
   - JSONL checkpointing (`--resume`) for multi-hour GPU batches.
   - Outputs `sim_suite`-compatible **JSON**, **Markdown**, and **interactive HTML** reports, plus side-by-side `--compare` branch delta reports.

4. **One-Command Windows / WSL2 RTX 3090 Launcher** (`scripts/windows/`):
   - Double-click `scripts/windows/run_heliora_sim_3090.bat` or run:
     `powershell -ExecutionPolicy Bypass -File scripts\windows\run_heliora_sim_3090.ps1 -Branch integration -Count 1000 -Backend metadrive -Multicam -Resume`

## Quick Usage (Linux / WSL2)

- Full 1,000+ scenario run: `./sim_full.sh feature/lateral-buffer --count 1000 --workers 4 --resume`
- Compare two branches: `./sim_full.sh --compare sim_reports_full/master_report.json sim_reports_full/feature__lateral-buffer_report.json --compare-out sim_reports_full/compare.md`
- Original 17-scenario quick validation: `./sim_suite.sh feature/lateral-buffer`

## Brake with the car's planner

By default these suites brake with an IDM follower plus `HelioraLongitudinalSafety.apply_lead`. The car
runs neither: it brakes with `LongitudinalPlanner.update`. To test the code the car runs, set
`HELIORA_SIM_PLANNER=car` for any suite, or `car+safety` to also turn the `HelioraLongitudinalSafety` option on:

- `HELIORA_SIM_PLANNER=car python tools/heliora_sim/realworld/run_congestion.py --specs <dir>`
- Braking smoothness only (105 runs, about 30 s): `python tools/heliora_sim/braking_scenarios.py`

In this mode there is no lane-change escape around stopped cars, because the car has none. Pedestrians, cyclists
and debris are not detected, because the driving model reports vehicles only as leads. Collisions with them in this
mode say nothing about the car's end-to-end model.
