# Heliora Full Simulation Report — `feature/longitudinal-safety`

- **Timestamp**: 2026-12-27T13:26:39.631221+00:00
- **Commit**: `529a3ffe7` — Add Heliora longitudinal safety overlay for cut-ins, pedestrians, and emergency braking
- **Backend**: `controls` (fidelity: controls-level closed-loop (100 Hz Tesla Model Y plant, real openpilot/opendbc controls, UAE perception noise model))
- **2026 Model Y Juniper AWD EPS FW Recognized**: `True`
- **Detected Branch Features**: openpilot.selfdrive.modeld.lateral_offset.LateralBufferController, openpilot.selfdrive.modeld.lateral_offset.CameraOffsetHelper, openpilot.selfdrive.controls.lib.heliora_longitudinal_safety.HelioraLongitudinalSafety
- **CameraOffset**: `True` | **Lateral Buffer**: `True`
- **Summary**: **966 PASS (94.7%)**, **30 WARN**, **24 FAIL** / 1020 scenarios (runtime: 112.68 s)

## Category Breakdown

| Category | Total | PASS | WARN | FAIL | Pass Rate | Mean Lat RMS (m) | Max Lat Dev (m) | Lane Dep. | Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adjacent_crowding` | 84 | 84 | 0 | 0 | 100.0% | 0.149 | 0.264 | 0 | 0 |
| `aggressive_cut_ins` | 83 | 83 | 0 | 0 | 100.0% | 0.003 | 0.017 | 0 | 0 |
| `compound_edge_cases` | 83 | 62 | 19 | 2 | 74.7% | 0.255 | 1.427 | 2 | 2 |
| `construction_zones` | 83 | 83 | 0 | 0 | 100.0% | 0.007 | 0.035 | 0 | 0 |
| `core_suite` | 17 | 16 | 0 | 1 | 94.1% | 0.177 | 1.975 | 1 | 0 |
| `curved_roads_and_ramps` | 84 | 84 | 0 | 0 | 100.0% | 0.108 | 0.311 | 0 | 0 |
| `lane_marking_wear` | 83 | 83 | 0 | 0 | 100.0% | 0.067 | 0.357 | 0 | 0 |
| `mount_tilt_offset_sweep` | 83 | 63 | 2 | 18 | 75.9% | 0.378 | 2.260 | 18 | 0 |
| `openscenario` | 3 | 3 | 0 | 0 | 100.0% | 0.004 | 0.015 | 0 | 0 |
| `pedestrians_and_urban` | 83 | 83 | 0 | 0 | 100.0% | 0.000 | 0.002 | 0 | 0 |
| `roundabouts` | 84 | 84 | 0 | 0 | 100.0% | 0.077 | 0.193 | 0 | 0 |
| `sand_haze_night_glare` | 83 | 83 | 0 | 0 | 100.0% | 0.060 | 0.308 | 0 | 0 |
| `stalled_and_lead_braking` | 83 | 80 | 0 | 3 | 96.4% | 0.001 | 0.013 | 0 | 3 |
| `uae_highway_multilane` | 84 | 75 | 9 | 0 | 89.3% | 0.165 | 0.621 | 0 | 0 |

## Non-Passing Scenarios (54 total, showing up to 50)

| Scenario | Category | Speed (km/h) | Lat RMS (m) | Lat Max (m) | Lane Dep. | Min Gap (m) | Status | Notes |
|---|---|---:|---:|---:|---:|---:|:---:|---|
| `mount_tilt_extreme` | `core_suite` | 100 | 1.904 | 1.975 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.975 m > 0.45 m |
| `compound_edge_cases_0003` | `compound_edge_cases` | 98 | 0.375 | 0.505 | 0 | 1.13 | **WARN** | lat_dev_max 0.505 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze |
| `stalled_and_lead_braking_0004` | `stalled_and_lead_braking` | 91 | 0.001 | 0.003 | 0 | -1.81 | **FAIL** | collision (min_gap=-1.81 m); disengagements=1; min_gap -1.81 m < 3.50 m |
| `compound_edge_cases_0006` | `compound_edge_cases` | 111 | 0.423 | 0.567 | 0 | 1.02 | **WARN** | lat_dev_max 0.567 m > 0.50 m; lat_buf=0.25 m; wx=sunset_glare |
| `mount_tilt_offset_sweep_0007` | `mount_tilt_offset_sweep` | 81 | 1.365 | 1.423 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.423 m > 0.40 m |
| `mount_tilt_offset_sweep_0010` | `mount_tilt_offset_sweep` | 86 | 0.516 | 0.541 | 0 | — | **WARN** | lat_dev_max 0.542 m > 0.40 m |
| `mount_tilt_offset_sweep_0011` | `mount_tilt_offset_sweep` | 96 | 1.902 | 1.992 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.992 m > 0.40 m |
| `mount_tilt_offset_sweep_0013` | `mount_tilt_offset_sweep` | 96 | 1.632 | 1.707 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.707 m > 0.40 m |
| `mount_tilt_offset_sweep_0014` | `mount_tilt_offset_sweep` | 102 | 1.975 | 2.069 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 2.069 m > 0.40 m |
| `mount_tilt_offset_sweep_0018` | `mount_tilt_offset_sweep` | 92 | 0.889 | 0.933 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 0.933 m > 0.40 m |
| `mount_tilt_offset_sweep_0019` | `mount_tilt_offset_sweep` | 105 | 2.007 | 2.107 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 2.107 m > 0.40 m |
| `uae_highway_multilane_0020` | `uae_highway_multilane` | 110 | 0.370 | 0.477 | 0 | 1.50 | **WARN** | lat_dev_max 0.477 m > 0.45 m; lat_buf=0.25 m; wx=sunset_glare |
| `compound_edge_cases_0020` | `compound_edge_cases` | 124 | 0.572 | 1.331 | 1 | -0.27 | **FAIL** | collision (min_gap=-0.27 m); disengagements=1; lane_departures=1; min_gap -0.27 m < 0.70 m; lat_dev_max 1.331 m > 0.50 m; lat_buf=0.25 m; wx=night |
| `mount_tilt_offset_sweep_0022` | `mount_tilt_offset_sweep` | 119 | 1.194 | 1.253 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.253 m > 0.40 m |
| `mount_tilt_offset_sweep_0023` | `mount_tilt_offset_sweep` | 118 | 2.117 | 2.219 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 2.219 m > 0.40 m |
| `compound_edge_cases_0024` | `compound_edge_cases` | 118 | 0.410 | 0.548 | 0 | 0.94 | **WARN** | lat_dev_max 0.548 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze |
| `uae_highway_multilane_0025` | `uae_highway_multilane` | 140 | 0.425 | 0.539 | 0 | 1.95 | **WARN** | lat_dev_max 0.539 m > 0.45 m; lat_buf=0.25 m; wx=sand_haze |
| `mount_tilt_offset_sweep_0028` | `mount_tilt_offset_sweep` | 110 | 1.820 | 1.910 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.910 m > 0.40 m |
| `mount_tilt_offset_sweep_0029` | `mount_tilt_offset_sweep` | 85 | 0.643 | 0.675 | 0 | — | **WARN** | lat_dev_max 0.675 m > 0.40 m |
| `stalled_and_lead_braking_0030` | `stalled_and_lead_braking` | 94 | 0.001 | 0.005 | 0 | -1.85 | **FAIL** | collision (min_gap=-1.85 m); disengagements=1; min_gap -1.85 m < 3.50 m |
| `mount_tilt_offset_sweep_0037` | `mount_tilt_offset_sweep` | 95 | 2.022 | 2.119 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 2.119 m > 0.40 m |
| `uae_highway_multilane_0038` | `uae_highway_multilane` | 100 | 0.341 | 0.458 | 0 | 2.14 | **WARN** | lat_dev_max 0.457 m > 0.45 m; lat_buf=0.25 m |
| `compound_edge_cases_0038` | `compound_edge_cases` | 99 | 0.382 | 0.514 | 0 | 1.09 | **WARN** | lat_dev_max 0.514 m > 0.50 m; lat_buf=0.25 m; wx=night |
| `compound_edge_cases_0039` | `compound_edge_cases` | 104 | 0.399 | 0.548 | 0 | 1.06 | **WARN** | lat_dev_max 0.548 m > 0.50 m; lat_buf=0.25 m; wx=sunset_glare |
| `compound_edge_cases_0041` | `compound_edge_cases` | 110 | 0.396 | 0.541 | 0 | 0.94 | **WARN** | lat_dev_max 0.541 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze |
| `uae_highway_multilane_0042` | `uae_highway_multilane` | 120 | 0.383 | 0.469 | 0 | 1.45 | **WARN** | lat_dev_max 0.469 m > 0.45 m; lat_buf=0.25 m; wx=sunset_glare |
| `mount_tilt_offset_sweep_0042` | `mount_tilt_offset_sweep` | 89 | 1.739 | 1.821 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.821 m > 0.40 m |
| `uae_highway_multilane_0043` | `uae_highway_multilane` | 120 | 0.501 | 0.620 | 0 | 1.45 | **WARN** | lat_dev_max 0.620 m > 0.45 m; lat_buf=0.25 m; wx=sand_haze |
| `mount_tilt_offset_sweep_0043` | `mount_tilt_offset_sweep` | 95 | 2.157 | 2.260 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 2.260 m > 0.40 m |
| `compound_edge_cases_0043` | `compound_edge_cases` | 112 | 0.419 | 0.578 | 0 | 1.06 | **WARN** | lat_dev_max 0.578 m > 0.50 m; lat_buf=0.25 m; wx=sunset_glare |
| `mount_tilt_offset_sweep_0046` | `mount_tilt_offset_sweep` | 114 | 0.833 | 0.873 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 0.873 m > 0.40 m |
| `uae_highway_multilane_0051` | `uae_highway_multilane` | 120 | 0.454 | 0.618 | 0 | 5.12 | **WARN** | lat_dev_max 0.618 m > 0.45 m; lat_buf=0.25 m |
| `mount_tilt_offset_sweep_0051` | `mount_tilt_offset_sweep` | 109 | 1.408 | 1.473 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.473 m > 0.40 m |
| `compound_edge_cases_0051` | `compound_edge_cases` | 104 | 0.370 | 0.504 | 0 | 1.23 | **WARN** | lat_dev_max 0.504 m > 0.50 m; lat_buf=0.25 m; wx=night |
| `compound_edge_cases_0052` | `compound_edge_cases` | 110 | 0.468 | 0.607 | 0 | 1.04 | **WARN** | lat_dev_max 0.607 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze |
| `compound_edge_cases_0054` | `compound_edge_cases` | 110 | 0.409 | 0.540 | 0 | 1.07 | **WARN** | lat_dev_max 0.540 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze |
| `compound_edge_cases_0055` | `compound_edge_cases` | 110 | 0.535 | 0.694 | 0 | 1.23 | **WARN** | lat_dev_max 0.694 m > 0.50 m; lat_buf=0.25 m; wx=night |
| `compound_edge_cases_0059` | `compound_edge_cases` | 125 | 0.601 | 1.427 | 1 | -0.38 | **FAIL** | collision (min_gap=-0.37 m); disengagements=1; lane_departures=1; min_gap -0.37 m < 0.70 m; lat_dev_max 1.427 m > 0.50 m; lat_buf=0.25 m; wx=sunset_glare |
| `mount_tilt_offset_sweep_0063` | `mount_tilt_offset_sweep` | 91 | 0.822 | 0.863 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 0.863 m > 0.40 m |
| `compound_edge_cases_0065` | `compound_edge_cases` | 113 | 0.399 | 0.515 | 0 | 1.11 | **WARN** | lat_dev_max 0.515 m > 0.50 m; lat_buf=0.25 m; wx=sunset_glare |
| `uae_highway_multilane_0066` | `uae_highway_multilane` | 120 | 0.384 | 0.471 | 0 | 1.50 | **WARN** | lat_dev_max 0.471 m > 0.45 m; lat_buf=0.25 m; wx=sunset_glare |
| `compound_edge_cases_0066` | `compound_edge_cases` | 110 | 0.330 | 0.509 | 0 | 1.17 | **WARN** | lat_dev_max 0.509 m > 0.50 m; lat_buf=0.25 m; wx=night |
| `mount_tilt_offset_sweep_0070` | `mount_tilt_offset_sweep` | 99 | 1.121 | 1.172 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.172 m > 0.40 m |
| `uae_highway_multilane_0071` | `uae_highway_multilane` | 140 | 0.405 | 0.513 | 0 | — | **WARN** | lat_dev_max 0.513 m > 0.45 m; wx=sand_haze |
| `uae_highway_multilane_0072` | `uae_highway_multilane` | 130 | 0.512 | 0.621 | 0 | 1.64 | **WARN** | lat_dev_max 0.621 m > 0.45 m; lat_buf=0.25 m; wx=sunset_glare |
| `compound_edge_cases_0072` | `compound_edge_cases` | 113 | 0.446 | 0.571 | 0 | 1.12 | **WARN** | lat_dev_max 0.571 m > 0.50 m; lat_buf=0.25 m; wx=sunset_glare |
| `compound_edge_cases_0073` | `compound_edge_cases` | 105 | 0.386 | 0.531 | 0 | 0.87 | **WARN** | lat_dev_max 0.531 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze |
| `compound_edge_cases_0075` | `compound_edge_cases` | 124 | 0.500 | 0.690 | 0 | 1.12 | **WARN** | lat_dev_max 0.690 m > 0.50 m; lat_buf=0.25 m; wx=night |
| `stalled_and_lead_braking_0077` | `stalled_and_lead_braking` | 91 | 0.003 | 0.007 | 0 | -1.87 | **FAIL** | collision (min_gap=-1.87 m); disengagements=1; min_gap -1.87 m < 3.50 m |
| `compound_edge_cases_0077` | `compound_edge_cases` | 125 | 0.541 | 0.761 | 0 | 1.05 | **WARN** | lat_dev_max 0.761 m > 0.50 m; lat_buf=0.25 m; wx=night |
