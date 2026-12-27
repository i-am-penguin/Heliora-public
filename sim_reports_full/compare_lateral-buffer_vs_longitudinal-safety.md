# Heliora Branch Comparison — `feature/lateral-buffer` vs `feature/longitudinal-safety`

| Metric | `feature/lateral-buffer` | `feature/longitudinal-safety` | Delta |
|---|---:|---:|---:|
| Total Scenarios | 1020 | 1020 | +0 |
| PASS | 894 (87.6%) | 966 (94.7%) | +72 |
| WARN | 57 | 30 | -27 |
| FAIL | 69 | 24 | -45 |

## Category Comparison

| Category | `feature/lateral-buffer` PASS | `feature/longitudinal-safety` PASS | PASS Delta | `feature/lateral-buffer` Mean Lat RMS | `feature/longitudinal-safety` Mean Lat RMS |
|---|---:|---:|---:|---:|---:|
| `adjacent_crowding` | 84/84 | 84/84 | +0 | 0.149 m | 0.149 m |
| `aggressive_cut_ins` | 57/83 | 83/83 | +26 | 0.003 m | 0.003 m |
| `compound_edge_cases` | 62/83 | 62/83 | +0 | 0.267 m | 0.255 m |
| `construction_zones` | 83/83 | 83/83 | +0 | 0.007 m | 0.007 m |
| `core_suite` | 16/17 | 16/17 | +0 | 0.177 m | 0.177 m |
| `curved_roads_and_ramps` | 84/84 | 84/84 | +0 | 0.108 m | 0.108 m |
| `lane_marking_wear` | 83/83 | 83/83 | +0 | 0.067 m | 0.067 m |
| `mount_tilt_offset_sweep` | 63/83 | 63/83 | +0 | 0.378 m | 0.378 m |
| `openscenario` | 1/3 | 3/3 | +2 | 0.004 m | 0.004 m |
| `pedestrians_and_urban` | 39/83 | 83/83 | +44 | 0.003 m | 0.000 m |
| `roundabouts` | 84/84 | 84/84 | +0 | 0.077 m | 0.077 m |
| `sand_haze_night_glare` | 83/83 | 83/83 | +0 | 0.060 m | 0.060 m |
| `stalled_and_lead_braking` | 80/83 | 80/83 | +0 | 0.001 m | 0.001 m |
| `uae_highway_multilane` | 75/84 | 75/84 | +0 | 0.165 m | 0.165 m |

## Scenario Status Transitions: **72 improved**, **0 regressed**

### Improvements (showing up to 25)
- `aggressive_cut_ins_0001`: FAIL -> **PASS** (lat_max 0.004 -> 0.004 m; buf=0.00 m)
- `pedestrians_and_urban_0001`: FAIL -> **PASS** (lat_max 0.002 -> 0.001 m; buf=0.00 m)
- `aggressive_cut_ins_0002`: FAIL -> **PASS** (lat_max 0.004 -> 0.004 m; buf=0.00 m)
- `aggressive_cut_ins_0003`: WARN -> **PASS** (lat_max 0.009 -> 0.009 m; buf=0.00 m)
- `pedestrians_and_urban_0004`: FAIL -> **PASS** (lat_max 0.002 -> 0.001 m; buf=0.00 m)
- `pedestrians_and_urban_0005`: FAIL -> **PASS** (lat_max 0.001 -> 0.001 m; buf=0.00 m)
- `pedestrians_and_urban_0006`: WARN -> **PASS** (lat_max 0.001 -> 0.000 m; buf=0.00 m)
- `aggressive_cut_ins_0008`: WARN -> **PASS** (lat_max 0.002 -> 0.002 m; buf=0.00 m)
- `pedestrians_and_urban_0008`: FAIL -> **PASS** (lat_max 0.002 -> 0.001 m; buf=0.00 m)
- `pedestrians_and_urban_0009`: FAIL -> **PASS** (lat_max 0.001 -> 0.001 m; buf=0.00 m)
- `pedestrians_and_urban_0010`: FAIL -> **PASS** (lat_max 0.002 -> 0.001 m; buf=0.00 m)
- `aggressive_cut_ins_0013`: FAIL -> **PASS** (lat_max 0.003 -> 0.002 m; buf=0.00 m)
- `pedestrians_and_urban_0013`: FAIL -> **PASS** (lat_max 0.003 -> 0.000 m; buf=0.00 m)
- `pedestrians_and_urban_0014`: WARN -> **PASS** (lat_max 0.073 -> 0.002 m; buf=0.00 m)
- `aggressive_cut_ins_0015`: WARN -> **PASS** (lat_max 0.006 -> 0.004 m; buf=0.00 m)
- `aggressive_cut_ins_0016`: FAIL -> **PASS** (lat_max 0.006 -> 0.006 m; buf=0.00 m)
- `pedestrians_and_urban_0016`: FAIL -> **PASS** (lat_max 0.002 -> 0.002 m; buf=0.00 m)
- `pedestrians_and_urban_0019`: FAIL -> **PASS** (lat_max 0.003 -> 0.001 m; buf=0.00 m)
- `aggressive_cut_ins_0020`: WARN -> **PASS** (lat_max 0.004 -> 0.004 m; buf=0.00 m)
- `pedestrians_and_urban_0020`: FAIL -> **PASS** (lat_max 0.002 -> 0.001 m; buf=0.00 m)
- `pedestrians_and_urban_0021`: WARN -> **PASS** (lat_max 0.072 -> 0.001 m; buf=0.00 m)
- `aggressive_cut_ins_0022`: FAIL -> **PASS** (lat_max 0.008 -> 0.008 m; buf=0.00 m)
- `pedestrians_and_urban_0023`: FAIL -> **PASS** (lat_max 0.002 -> 0.000 m; buf=0.00 m)
- `aggressive_cut_ins_0025`: WARN -> **PASS** (lat_max 0.015 -> 0.014 m; buf=0.00 m)
- `pedestrians_and_urban_0025`: FAIL -> **PASS** (lat_max 0.003 -> 0.001 m; buf=0.00 m)
