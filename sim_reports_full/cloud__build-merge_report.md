# Heliora Full Simulation Report — `cloud/build-merge`

- **Timestamp**: 2026-12-27T13:45:40.409750+00:00
- **Commit**: `5a31d6f47` — Fix Params defaults and tests after Heliora merge
- **Backend**: `controls` (fidelity: controls-level closed-loop (100 Hz Tesla Model Y plant, real openpilot/opendbc controls, UAE perception noise model))
- **2026 Model Y Juniper AWD EPS FW Recognized**: `True`
- **Detected Branch Features**: openpilot.selfdrive.modeld.lateral_offset.LateralBufferController, openpilot.selfdrive.modeld.lateral_offset.CameraOffsetHelper, openpilot.selfdrive.heliora.uae, openpilot.selfdrive.heliora.uae_signs, openpilot.selfdrive.heliora.uae_rules, openpilot.system.heliora_multicam.fusion.MultiCamFusionEngine
- **CameraOffset**: `True` | **Lateral Buffer**: `True`
- **Summary**: **898 PASS (87.6%)**, **58 WARN**, **69 FAIL** / 1025 scenarios (runtime: 44.72 s)

## Category Breakdown

| Category | Total | PASS | WARN | FAIL | Pass Rate | Mean Lat RMS (m) | Max Lat Dev (m) | Lane Dep. | Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adjacent_crowding` | 84 | 84 | 0 | 0 | 100.0% | 0.149 | 0.264 | 0 | 0 |
| `aggressive_cut_ins` | 83 | 57 | 17 | 9 | 68.7% | 0.003 | 0.022 | 0 | 9 |
| `compound_edge_cases` | 83 | 62 | 19 | 2 | 74.7% | 0.267 | 2.398 | 2 | 2 |
| `construction_zones` | 83 | 83 | 0 | 0 | 100.0% | 0.007 | 0.035 | 0 | 0 |
| `core_suite` | 22 | 20 | 1 | 1 | 90.9% | 0.174 | 1.975 | 1 | 0 |
| `curved_roads_and_ramps` | 84 | 84 | 0 | 0 | 100.0% | 0.108 | 0.311 | 0 | 0 |
| `lane_marking_wear` | 83 | 83 | 0 | 0 | 100.0% | 0.067 | 0.357 | 0 | 0 |
| `mount_tilt_offset_sweep` | 83 | 63 | 2 | 18 | 75.9% | 0.378 | 2.260 | 18 | 0 |
| `openscenario` | 3 | 1 | 0 | 2 | 33.3% | 0.004 | 0.017 | 0 | 2 |
| `pedestrians_and_urban` | 83 | 39 | 10 | 34 | 47.0% | 0.003 | 0.088 | 0 | 34 |
| `roundabouts` | 84 | 84 | 0 | 0 | 100.0% | 0.077 | 0.193 | 0 | 0 |
| `sand_haze_night_glare` | 83 | 83 | 0 | 0 | 100.0% | 0.060 | 0.308 | 0 | 0 |
| `stalled_and_lead_braking` | 83 | 80 | 0 | 3 | 96.4% | 0.001 | 0.013 | 0 | 3 |
| `uae_highway_multilane` | 84 | 75 | 9 | 0 | 89.3% | 0.165 | 0.621 | 0 | 0 |

## Non-Passing Scenarios (127 total, showing up to 50)

| Scenario | Category | Speed (km/h) | Lat RMS (m) | Lat Max (m) | Lane Dep. | Min Gap (m) | Status | Notes |
|---|---|---:|---:|---:|---:|---:|:---:|---|
| `mount_tilt_extreme` | `core_suite` | 100 | 1.904 | 1.975 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.975 m > 0.45 m |
| `multicam_mount_tilt_rescue` | `core_suite` | 100 | 0.453 | 0.469 | 0 | — | **WARN** | lat_dev_max 0.469 m > 0.45 m |
| `aggressive_cut_ins_0001` | `aggressive_cut_ins` | 76 | 0.001 | 0.004 | 0 | -1.94 | **FAIL** | collision (min_gap=-1.94 m); disengagements=1; min_gap -1.94 m < 4.00 m |
| `pedestrians_and_urban_0001` | `pedestrians_and_urban` | 52 | 0.001 | 0.002 | 0 | -0.14 | **FAIL** | collision (min_gap=-0.14 m); disengagements=1; min_gap -0.14 m < 3.00 m |
| `aggressive_cut_ins_0002` | `aggressive_cut_ins` | 105 | 0.001 | 0.004 | 0 | -0.48 | **FAIL** | collision (min_gap=-0.48 m); disengagements=1; min_gap -0.48 m < 4.00 m |
| `aggressive_cut_ins_0003` | `aggressive_cut_ins` | 123 | 0.004 | 0.009 | 0 | 3.96 | **WARN** | min_gap 3.96 m < 4.00 m |
| `compound_edge_cases_0003` | `compound_edge_cases` | 98 | 0.375 | 0.505 | 0 | 1.13 | **WARN** | lat_dev_max 0.505 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze |
| `stalled_and_lead_braking_0004` | `stalled_and_lead_braking` | 91 | 0.001 | 0.003 | 0 | -1.81 | **FAIL** | collision (min_gap=-1.81 m); disengagements=1; min_gap -1.81 m < 3.50 m |
| `pedestrians_and_urban_0004` | `pedestrians_and_urban` | 40 | 0.001 | 0.002 | 0 | -1.30 | **FAIL** | collision (min_gap=-1.30 m); disengagements=1; min_gap -1.30 m < 3.00 m |
| `pedestrians_and_urban_0005` | `pedestrians_and_urban` | 50 | 0.001 | 0.001 | 0 | -0.14 | **FAIL** | collision (min_gap=-0.14 m); disengagements=1; min_gap -0.14 m < 3.00 m |
| `pedestrians_and_urban_0006` | `pedestrians_and_urban` | 37 | 0.000 | 0.001 | 0 | 2.30 | **WARN** | min_gap 2.30 m < 3.00 m |
| `compound_edge_cases_0006` | `compound_edge_cases` | 111 | 0.423 | 0.567 | 0 | 1.02 | **WARN** | lat_dev_max 0.567 m > 0.50 m; lat_buf=0.25 m; wx=sunset_glare |
| `mount_tilt_offset_sweep_0007` | `mount_tilt_offset_sweep` | 81 | 1.365 | 1.423 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.423 m > 0.40 m |
| `aggressive_cut_ins_0008` | `aggressive_cut_ins` | 73 | 0.001 | 0.002 | 0 | 2.82 | **WARN** | min_gap 2.82 m < 4.00 m |
| `pedestrians_and_urban_0008` | `pedestrians_and_urban` | 46 | 0.001 | 0.002 | 0 | -0.35 | **FAIL** | collision (min_gap=-0.35 m); disengagements=1; min_gap -0.35 m < 3.00 m |
| `pedestrians_and_urban_0009` | `pedestrians_and_urban` | 38 | 0.001 | 0.001 | 0 | -0.55 | **FAIL** | collision (min_gap=-0.55 m); disengagements=1; min_gap -0.55 m < 3.00 m |
| `pedestrians_and_urban_0010` | `pedestrians_and_urban` | 52 | 0.001 | 0.002 | 0 | -1.05 | **FAIL** | collision (min_gap=-1.05 m); disengagements=1; min_gap -1.05 m < 3.00 m |
| `mount_tilt_offset_sweep_0010` | `mount_tilt_offset_sweep` | 86 | 0.516 | 0.541 | 0 | — | **WARN** | lat_dev_max 0.542 m > 0.40 m |
| `mount_tilt_offset_sweep_0011` | `mount_tilt_offset_sweep` | 96 | 1.902 | 1.992 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.992 m > 0.40 m |
| `aggressive_cut_ins_0013` | `aggressive_cut_ins` | 75 | 0.001 | 0.003 | 0 | -1.94 | **FAIL** | collision (min_gap=-1.94 m); disengagements=1; min_gap -1.94 m < 4.00 m |
| `pedestrians_and_urban_0013` | `pedestrians_and_urban` | 52 | 0.001 | 0.003 | 0 | -1.03 | **FAIL** | collision (min_gap=-1.03 m); disengagements=1; min_gap -1.03 m < 3.00 m |
| `mount_tilt_offset_sweep_0013` | `mount_tilt_offset_sweep` | 96 | 1.632 | 1.707 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.707 m > 0.40 m |
| `pedestrians_and_urban_0014` | `pedestrians_and_urban` | 54 | 0.027 | 0.073 | 0 | 0.82 | **WARN** | min_gap 0.82 m < 3.00 m; lat_buf=0.15 m |
| `mount_tilt_offset_sweep_0014` | `mount_tilt_offset_sweep` | 102 | 1.975 | 2.069 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 2.069 m > 0.40 m |
| `aggressive_cut_ins_0015` | `aggressive_cut_ins` | 106 | 0.003 | 0.006 | 0 | 3.22 | **WARN** | min_gap 3.22 m < 4.00 m |
| `aggressive_cut_ins_0016` | `aggressive_cut_ins` | 98 | 0.004 | 0.006 | 0 | -1.94 | **FAIL** | collision (min_gap=-1.94 m); disengagements=1; min_gap -1.94 m < 4.00 m |
| `pedestrians_and_urban_0016` | `pedestrians_and_urban` | 55 | 0.001 | 0.002 | 0 | -1.20 | **FAIL** | collision (min_gap=-1.20 m); disengagements=1; min_gap -1.20 m < 3.00 m |
| `mount_tilt_offset_sweep_0018` | `mount_tilt_offset_sweep` | 92 | 0.889 | 0.933 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 0.933 m > 0.40 m |
| `pedestrians_and_urban_0019` | `pedestrians_and_urban` | 45 | 0.001 | 0.003 | 0 | -1.24 | **FAIL** | collision (min_gap=-1.24 m); disengagements=1; min_gap -1.24 m < 3.00 m |
| `mount_tilt_offset_sweep_0019` | `mount_tilt_offset_sweep` | 105 | 2.007 | 2.107 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 2.107 m > 0.40 m |
| `uae_highway_multilane_0020` | `uae_highway_multilane` | 110 | 0.370 | 0.477 | 0 | 1.50 | **WARN** | lat_dev_max 0.477 m > 0.45 m; lat_buf=0.25 m; wx=sunset_glare |
| `aggressive_cut_ins_0020` | `aggressive_cut_ins` | 91 | 0.002 | 0.004 | 0 | 2.33 | **WARN** | min_gap 2.33 m < 4.00 m |
| `pedestrians_and_urban_0020` | `pedestrians_and_urban` | 50 | 0.001 | 0.002 | 0 | -0.82 | **FAIL** | collision (min_gap=-0.82 m); disengagements=1; min_gap -0.82 m < 3.00 m |
| `compound_edge_cases_0020` | `compound_edge_cases` | 124 | 1.045 | 2.264 | 1 | -1.20 | **FAIL** | collision (min_gap=-1.20 m); disengagements=1; lane_departures=1; min_gap -1.20 m < 0.70 m; lat_dev_max 2.264 m > 0.50 m; lat_buf=0.25 m; wx=night |
| `pedestrians_and_urban_0021` | `pedestrians_and_urban` | 53 | 0.027 | 0.072 | 0 | 0.60 | **WARN** | min_gap 0.60 m < 3.00 m; lat_buf=0.15 m |
| `aggressive_cut_ins_0022` | `aggressive_cut_ins` | 109 | 0.003 | 0.008 | 0 | -0.36 | **FAIL** | collision (min_gap=-0.36 m); disengagements=1; min_gap -0.36 m < 4.00 m |
| `mount_tilt_offset_sweep_0022` | `mount_tilt_offset_sweep` | 119 | 1.194 | 1.253 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.253 m > 0.40 m |
| `pedestrians_and_urban_0023` | `pedestrians_and_urban` | 41 | 0.001 | 0.002 | 0 | -1.29 | **FAIL** | collision (min_gap=-1.29 m); disengagements=1; min_gap -1.29 m < 3.00 m |
| `mount_tilt_offset_sweep_0023` | `mount_tilt_offset_sweep` | 118 | 2.117 | 2.219 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 2.219 m > 0.40 m |
| `compound_edge_cases_0024` | `compound_edge_cases` | 118 | 0.410 | 0.548 | 0 | 0.94 | **WARN** | lat_dev_max 0.548 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze |
| `uae_highway_multilane_0025` | `uae_highway_multilane` | 140 | 0.425 | 0.539 | 0 | 1.95 | **WARN** | lat_dev_max 0.539 m > 0.45 m; lat_buf=0.25 m; wx=sand_haze |
| `aggressive_cut_ins_0025` | `aggressive_cut_ins` | 124 | 0.007 | 0.015 | 0 | 3.42 | **WARN** | min_gap 3.42 m < 4.00 m |
| `pedestrians_and_urban_0025` | `pedestrians_and_urban` | 54 | 0.002 | 0.003 | 0 | -1.34 | **FAIL** | collision (min_gap=-1.34 m); disengagements=1; min_gap -1.34 m < 3.00 m |
| `pedestrians_and_urban_0027` | `pedestrians_and_urban` | 40 | 0.000 | 0.000 | 0 | 1.41 | **WARN** | min_gap 1.41 m < 3.00 m |
| `mount_tilt_offset_sweep_0028` | `mount_tilt_offset_sweep` | 110 | 1.820 | 1.910 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.910 m > 0.40 m |
| `mount_tilt_offset_sweep_0029` | `mount_tilt_offset_sweep` | 85 | 0.643 | 0.675 | 0 | — | **WARN** | lat_dev_max 0.675 m > 0.40 m |
| `aggressive_cut_ins_0030` | `aggressive_cut_ins` | 93 | 0.001 | 0.002 | 0 | 3.01 | **WARN** | min_gap 3.01 m < 4.00 m |
| `stalled_and_lead_braking_0030` | `stalled_and_lead_braking` | 94 | 0.001 | 0.005 | 0 | -1.85 | **FAIL** | collision (min_gap=-1.85 m); disengagements=1; min_gap -1.85 m < 3.50 m |
| `aggressive_cut_ins_0031` | `aggressive_cut_ins` | 100 | 0.002 | 0.003 | 0 | 3.58 | **WARN** | min_gap 3.58 m < 4.00 m |
| `pedestrians_and_urban_0032` | `pedestrians_and_urban` | 55 | 0.024 | 0.066 | 0 | 0.52 | **WARN** | min_gap 0.52 m < 3.00 m; lat_buf=0.14 m |
