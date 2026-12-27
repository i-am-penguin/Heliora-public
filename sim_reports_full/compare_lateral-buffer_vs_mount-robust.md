# Heliora Branch Comparison — `feature/lateral-buffer` vs `feature/mount-robust`

| Metric | `feature/lateral-buffer` | `feature/mount-robust` | Delta |
|---|---:|---:|---:|
| Total Scenarios | 1020 | 1020 | +0 |
| PASS | 894 (87.6%) | 915 (89.7%) | +21 |
| WARN | 57 | 55 | -2 |
| FAIL | 69 | 50 | -19 |

## Category Comparison

| Category | `feature/lateral-buffer` PASS | `feature/mount-robust` PASS | PASS Delta | `feature/lateral-buffer` Mean Lat RMS | `feature/mount-robust` Mean Lat RMS |
|---|---:|---:|---:|---:|---:|
| `adjacent_crowding` | 84/84 | 84/84 | +0 | 0.149 m | 0.149 m |
| `aggressive_cut_ins` | 57/83 | 57/83 | +0 | 0.003 m | 0.003 m |
| `compound_edge_cases` | 62/83 | 62/83 | +0 | 0.267 m | 0.267 m |
| `construction_zones` | 83/83 | 83/83 | +0 | 0.007 m | 0.007 m |
| `core_suite` | 16/17 | 17/17 | +1 | 0.177 m | 0.066 m |
| `curved_roads_and_ramps` | 84/84 | 84/84 | +0 | 0.108 m | 0.108 m |
| `lane_marking_wear` | 83/83 | 83/83 | +0 | 0.067 m | 0.067 m |
| `mount_tilt_offset_sweep` | 63/83 | 83/83 | +20 | 0.378 m | 0.034 m |
| `openscenario` | 1/3 | 1/3 | +0 | 0.003 m | 0.006 m |
| `pedestrians_and_urban` | 39/83 | 39/83 | +0 | 0.003 m | 0.003 m |
| `roundabouts` | 84/84 | 84/84 | +0 | 0.077 m | 0.077 m |
| `sand_haze_night_glare` | 83/83 | 83/83 | +0 | 0.060 m | 0.060 m |
| `stalled_and_lead_braking` | 80/83 | 80/83 | +0 | 0.001 m | 0.001 m |
| `uae_highway_multilane` | 75/84 | 75/84 | +0 | 0.165 m | 0.165 m |

## Scenario Status Transitions: **21 improved**, **0 regressed**

### Improvements (showing up to 25)
- `mount_tilt_extreme`: FAIL -> **PASS** (lat_max 1.975 -> 0.055 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0007`: FAIL -> **PASS** (lat_max 1.423 -> 0.044 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0010`: WARN -> **PASS** (lat_max 0.541 -> 0.050 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0011`: FAIL -> **PASS** (lat_max 1.992 -> 0.046 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0013`: FAIL -> **PASS** (lat_max 1.707 -> 0.048 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0014`: FAIL -> **PASS** (lat_max 2.069 -> 0.054 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0018`: FAIL -> **PASS** (lat_max 0.933 -> 0.050 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0019`: FAIL -> **PASS** (lat_max 2.107 -> 0.065 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0022`: FAIL -> **PASS** (lat_max 1.253 -> 0.066 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0023`: FAIL -> **PASS** (lat_max 2.219 -> 0.061 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0028`: FAIL -> **PASS** (lat_max 1.910 -> 0.061 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0029`: WARN -> **PASS** (lat_max 0.675 -> 0.051 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0037`: FAIL -> **PASS** (lat_max 2.119 -> 0.047 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0042`: FAIL -> **PASS** (lat_max 1.821 -> 0.049 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0043`: FAIL -> **PASS** (lat_max 2.260 -> 0.050 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0046`: FAIL -> **PASS** (lat_max 0.873 -> 0.066 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0051`: FAIL -> **PASS** (lat_max 1.473 -> 0.061 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0063`: FAIL -> **PASS** (lat_max 0.863 -> 0.056 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0070`: FAIL -> **PASS** (lat_max 1.172 -> 0.057 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0079`: FAIL -> **PASS** (lat_max 1.796 -> 0.052 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0082`: FAIL -> **PASS** (lat_max 1.496 -> 0.073 m; buf=0.00 m)
