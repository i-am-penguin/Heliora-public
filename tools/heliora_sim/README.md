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

## Road Test Against a Skilled Driver (`road_test/`)

427 driving scenarios from 124 situations, each driven by the car's real lead tracking, planner and controllers and by a model of a skilled human driver (UN Regulation 157: sees a hazard, needs 0.4 s to judge it and 0.75 s to react, then brakes at 0.774 g). A scenario fails when the car does worse than that driver has to: it hits something the driver avoids, leaves the lane, brakes for nothing, follows too closely, gets stuck or takes an unmarked bump too fast.

- Everything: `python tools/heliora_sim/road_test/run.py`, with the optional features on: add `--options`
- Part of it: `--only cut_in -v` (part of a name, or a family such as `public`)
- As tests: `python tools/test_runner.py tools/heliora_sim/road_test/tests`. A problem listed in `known_problems.json` is reported as skipped; a new or clearly worse one fails. After a fix, run `run.py --record` and commit the file.

The `roadworks` family has cones and things on the road. The `public` family repeats openpilot's own braking manoeuvres and the Euro NCAP emergency braking tests.

What it can't show: the driving model does not run, so what the camera reports (range, delay, noise) is an assumption, and as shipped the planner here is never told about people on foot. Tesla's own emergency braking is not simulated. Passing says that the planner and controls react well enough, not that the car is safe on the road.

## Merging and Lane Changes in Traffic (`merge_scenarios.py`)

60 closed-loop situations: changes beside traffic, a lane that ends, joining a faster road, and Tesla signals that are missing or frozen.

- As shipped: `python -m tools.heliora_sim.merge_scenarios`, with the object detector: add `--detector`

The steering of the driving model during a change, Tesla's blind spot zone and the drivers around us are models, so the numbers compare versions. They don't show how the car does on the road.

## Ghost Swerves (`ghost_swerve_scenarios.py`)

Closed-loop scenarios with no real obstacle that requires evasion: clean roads, phantom and flickering detections, shadows, kerbside cars and people, oncoming traffic, cones and debris beside the path, and stoppable braking leads. The exact definition is in the file. Only zero ghost swerves passes.

```bash
python tools/heliora_sim/ghost_swerve_scenarios.py --seeds 3 --json ghost_swerve_report.json
./sim_suite.sh --ghost-swerve --seeds 3 --json ghost_swerve_report.json
python tools/heliora_sim/runner.py --ghost-swerve
```

The baseline on `heliora/v6-candidate` (75f5f13) is recorded in `ghost_swerve_baseline_v6.json`: 11 of 180 runs fail, all with the optional lateral buffer enabled.

The default runs both shipped settings and the optional detector, longitudinal safety and lateral buffer. Any ghost swerve exits with 1; errors, collisions or failure to brake for the stoppable lead exit with 2.
