# Heliora Full Simulation Report — `feature/laneless`

- **Timestamp**: 2026-12-27T16:47:31.075994+00:00
- **Commit**: `327119ff3` — Add AARCH64_BUILD_REPORT.md for the comma four native prebuilt
- **Backend**: `controls` (fidelity: controls-level closed-loop (100 Hz Tesla Model Y plant, real openpilot/opendbc controls, UAE perception noise model))
- **2026 Model Y Juniper AWD EPS FW Recognized**: `True`
- **Detected Branch Features**: openpilot.selfdrive.modeld.lateral_offset.LateralBufferController, openpilot.selfdrive.modeld.lateral_offset.CameraOffsetHelper, openpilot.selfdrive.heliora.uae
- **CameraOffset**: `True` | **Lateral Buffer**: `True`
- **Summary**: **78 PASS (88.6%)**, **2 WARN**, **8 FAIL** / 88 scenarios (runtime: 94.48 s)

## Category Breakdown

| Category | Total | PASS | WARN | FAIL | Pass Rate | Mean Lat RMS (m) | Max Lat Dev (m) | Lane Dep. | Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adjacent_crowding` | 4 | 4 | 0 | 0 | 100.0% | 0.146 | 0.259 | 0 | 0 |
| `aggressive_cut_ins` | 4 | 1 | 1 | 2 | 25.0% | 0.002 | 0.009 | 0 | 2 |
| `compound_edge_cases` | 4 | 3 | 1 | 0 | 75.0% | 0.234 | 0.505 | 0 | 0 |
| `construction_zones` | 4 | 4 | 0 | 0 | 100.0% | 0.009 | 0.035 | 0 | 0 |
| `core_suite` | 37 | 36 | 0 | 1 | 97.3% | 0.120 | 1.975 | 1 | 0 |
| `curved_roads_and_ramps` | 4 | 4 | 0 | 0 | 100.0% | 0.072 | 0.161 | 0 | 0 |
| `lane_marking_wear` | 4 | 4 | 0 | 0 | 100.0% | 0.038 | 0.147 | 0 | 0 |
| `mount_tilt_offset_sweep` | 4 | 4 | 0 | 0 | 100.0% | 0.033 | 0.058 | 0 | 0 |
| `openscenario` | 3 | 1 | 0 | 2 | 33.3% | 0.004 | 0.011 | 0 | 2 |
| `pedestrians_and_urban` | 4 | 2 | 0 | 2 | 50.0% | 0.001 | 0.002 | 0 | 2 |
| `roundabouts` | 4 | 4 | 0 | 0 | 100.0% | 0.076 | 0.186 | 0 | 0 |
| `sand_haze_night_glare` | 4 | 4 | 0 | 0 | 100.0% | 0.027 | 0.061 | 0 | 0 |
| `stalled_and_lead_braking` | 4 | 3 | 0 | 1 | 75.0% | 0.002 | 0.007 | 0 | 1 |
| `uae_highway_multilane` | 4 | 4 | 0 | 0 | 100.0% | 0.077 | 0.254 | 0 | 0 |

## Non-Passing Scenarios (10 total, showing up to 50)

| Scenario | Category | Speed (km/h) | Lat RMS (m) | Lat Max (m) | Lane Dep. | Min Gap (m) | Status | Notes |
|---|---|---:|---:|---:|---:|---:|:---:|---|
| `mount_tilt_extreme` | `core_suite` | 100 | 1.904 | 1.975 | 1 | — | **FAIL** | lane_departures=1; lat_dev_max 1.975 m > 0.45 m |
| `aggressive_cut_ins_0001` | `aggressive_cut_ins` | 76 | 0.001 | 0.004 | 0 | -1.94 | **FAIL** | collision (min_gap=-1.94 m); disengagements=1; min_gap -1.94 m < 4.00 m |
| `pedestrians_and_urban_0001` | `pedestrians_and_urban` | 52 | 0.001 | 0.002 | 0 | -0.14 | **FAIL** | collision (min_gap=-0.14 m); disengagements=1; min_gap -0.14 m < 3.00 m |
| `aggressive_cut_ins_0002` | `aggressive_cut_ins` | 105 | 0.001 | 0.004 | 0 | -0.48 | **FAIL** | collision (min_gap=-0.48 m); disengagements=1; min_gap -0.48 m < 4.00 m |
| `aggressive_cut_ins_0003` | `aggressive_cut_ins` | 123 | 0.004 | 0.009 | 0 | 3.96 | **WARN** | min_gap 3.96 m < 4.00 m |
| `compound_edge_cases_0003` | `compound_edge_cases` | 98 | 0.375 | 0.505 | 0 | 1.13 | **WARN** | lat_dev_max 0.505 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze |
| `stalled_and_lead_braking_0004` | `stalled_and_lead_braking` | 91 | 0.001 | 0.003 | 0 | -1.81 | **FAIL** | collision (min_gap=-1.81 m); disengagements=1; min_gap -1.81 m < 3.50 m |
| `pedestrians_and_urban_0004` | `pedestrians_and_urban` | 40 | 0.001 | 0.002 | 0 | -1.30 | **FAIL** | collision (min_gap=-1.30 m); disengagements=1; min_gap -1.30 m < 3.00 m |
| `xosc_dubai_night_pedestrian` | `openscenario` | 45 | 0.005 | 0.011 | 0 | -1.27 | **FAIL** | collision (min_gap=-1.27 m); disengagements=1; min_gap -1.27 m < 3.00 m; lat_buf=0.02 m; wx=night |
| `xosc_uae_highway_cut_in` | `openscenario` | 110 | 0.002 | 0.006 | 0 | -0.80 | **FAIL** | collision (min_gap=-0.80 m); disengagements=1; min_gap -0.80 m < 3.00 m |
