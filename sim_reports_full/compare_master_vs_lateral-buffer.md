# Heliora Branch Comparison — `master` vs `feature/lateral-buffer`

| Metric | `master` | `feature/lateral-buffer` | Delta |
|---|---:|---:|---:|
| Total Scenarios | 1020 | 1020 | +0 |
| PASS | 887 (87.0%) | 894 (87.6%) | +7 |
| WARN | 64 | 57 | -7 |
| FAIL | 69 | 69 | +0 |

## Category Comparison

| Category | `master` PASS | `feature/lateral-buffer` PASS | PASS Delta | `master` Mean Lat RMS | `feature/lateral-buffer` Mean Lat RMS |
|---|---:|---:|---:|---:|---:|
| `adjacent_crowding` | 84/84 | 84/84 | +0 | 0.004 m | 0.149 m |
| `aggressive_cut_ins` | 57/83 | 57/83 | +0 | 0.003 m | 0.003 m |
| `compound_edge_cases` | 64/83 | 62/83 | -2 | 0.265 m | 0.267 m |
| `construction_zones` | 83/83 | 83/83 | +0 | 0.007 m | 0.007 m |
| `core_suite` | 15/17 | 16/17 | +1 | 0.155 m | 0.177 m |
| `curved_roads_and_ramps` | 84/84 | 84/84 | +0 | 0.108 m | 0.108 m |
| `lane_marking_wear` | 83/83 | 83/83 | +0 | 0.067 m | 0.067 m |
| `mount_tilt_offset_sweep` | 47/83 | 63/83 | +16 | 0.465 m | 0.378 m |
| `openscenario` | 1/3 | 1/3 | +0 | 0.004 m | 0.003 m |
| `pedestrians_and_urban` | 39/83 | 39/83 | +0 | 0.001 m | 0.003 m |
| `roundabouts` | 84/84 | 84/84 | +0 | 0.077 m | 0.077 m |
| `sand_haze_night_glare` | 83/83 | 83/83 | +0 | 0.060 m | 0.060 m |
| `stalled_and_lead_braking` | 80/83 | 80/83 | +0 | 0.001 m | 0.001 m |
| `uae_highway_multilane` | 83/84 | 75/84 | -8 | 0.072 m | 0.165 m |

## Scenario Status Transitions: **31 improved**, **24 regressed**

### Regressions (showing up to 25)
- `compound_edge_cases_0003`: PASS -> **WARN** (lat_max 0.456 -> 0.505 m; lat_dev_max 0.505 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze)
- `compound_edge_cases_0006`: PASS -> **WARN** (lat_max 0.286 -> 0.567 m; lat_dev_max 0.567 m > 0.50 m; lat_buf=0.25 m; wx=sunset_glare)
- `uae_highway_multilane_0020`: PASS -> **WARN** (lat_max 0.227 -> 0.477 m; lat_dev_max 0.477 m > 0.45 m; lat_buf=0.25 m; wx=sunset_glare)
- `compound_edge_cases_0024`: PASS -> **WARN** (lat_max 0.238 -> 0.548 m; lat_dev_max 0.548 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze)
- `uae_highway_multilane_0025`: PASS -> **WARN** (lat_max 0.294 -> 0.539 m; lat_dev_max 0.539 m > 0.45 m; lat_buf=0.25 m; wx=sand_haze)
- `uae_highway_multilane_0038`: PASS -> **WARN** (lat_max 0.222 -> 0.458 m; lat_dev_max 0.457 m > 0.45 m; lat_buf=0.25 m)
- `compound_edge_cases_0038`: PASS -> **WARN** (lat_max 0.440 -> 0.514 m; lat_dev_max 0.514 m > 0.50 m; lat_buf=0.25 m; wx=night)
- `compound_edge_cases_0039`: PASS -> **WARN** (lat_max 0.166 -> 0.548 m; lat_dev_max 0.548 m > 0.50 m; lat_buf=0.25 m; wx=sunset_glare)
- `compound_edge_cases_0041`: PASS -> **WARN** (lat_max 0.240 -> 0.541 m; lat_dev_max 0.541 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze)
- `uae_highway_multilane_0042`: PASS -> **WARN** (lat_max 0.262 -> 0.469 m; lat_dev_max 0.469 m > 0.45 m; lat_buf=0.25 m; wx=sunset_glare)
- `uae_highway_multilane_0043`: PASS -> **WARN** (lat_max 0.371 -> 0.620 m; lat_dev_max 0.620 m > 0.45 m; lat_buf=0.25 m; wx=sand_haze)
- `compound_edge_cases_0043`: PASS -> **WARN** (lat_max 0.227 -> 0.578 m; lat_dev_max 0.578 m > 0.50 m; lat_buf=0.25 m; wx=sunset_glare)
- `uae_highway_multilane_0051`: PASS -> **WARN** (lat_max 0.398 -> 0.618 m; lat_dev_max 0.618 m > 0.45 m; lat_buf=0.25 m)
- `compound_edge_cases_0051`: PASS -> **WARN** (lat_max 0.380 -> 0.504 m; lat_dev_max 0.504 m > 0.50 m; lat_buf=0.25 m; wx=night)
- `compound_edge_cases_0054`: PASS -> **WARN** (lat_max 0.461 -> 0.540 m; lat_dev_max 0.540 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze)
- `compound_edge_cases_0055`: PASS -> **WARN** (lat_max 0.249 -> 0.694 m; lat_dev_max 0.694 m > 0.50 m; lat_buf=0.25 m; wx=night)
- `compound_edge_cases_0065`: PASS -> **WARN** (lat_max 0.467 -> 0.515 m; lat_dev_max 0.515 m > 0.50 m; lat_buf=0.25 m; wx=sunset_glare)
- `uae_highway_multilane_0066`: PASS -> **WARN** (lat_max 0.239 -> 0.471 m; lat_dev_max 0.471 m > 0.45 m; lat_buf=0.25 m; wx=sunset_glare)
- `compound_edge_cases_0066`: PASS -> **WARN** (lat_max 0.451 -> 0.509 m; lat_dev_max 0.509 m > 0.50 m; lat_buf=0.25 m; wx=night)
- `uae_highway_multilane_0072`: PASS -> **WARN** (lat_max 0.372 -> 0.621 m; lat_dev_max 0.621 m > 0.45 m; lat_buf=0.25 m; wx=sunset_glare)
- `compound_edge_cases_0073`: PASS -> **WARN** (lat_max 0.439 -> 0.531 m; lat_dev_max 0.531 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze)
- `compound_edge_cases_0077`: PASS -> **WARN** (lat_max 0.328 -> 0.761 m; lat_dev_max 0.761 m > 0.50 m; lat_buf=0.25 m; wx=night)
- `compound_edge_cases_0079`: PASS -> **WARN** (lat_max 0.385 -> 0.511 m; lat_dev_max 0.511 m > 0.50 m; lat_buf=0.25 m; wx=night)
- `compound_edge_cases_0080`: PASS -> **WARN** (lat_max 0.434 -> 0.535 m; lat_dev_max 0.535 m > 0.50 m; lat_buf=0.25 m; wx=sand_haze)

### Improvements (showing up to 25)
- `mount_lateral_offset`: WARN -> **PASS** (lat_max 0.250 -> 0.000 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0003`: WARN -> **PASS** (lat_max 0.223 -> 0.058 m; buf=0.00 m)
- `compound_edge_cases_0009`: WARN -> **PASS** (lat_max 0.698 -> 0.436 m; buf=0.25 m)
- `mount_tilt_offset_sweep_0012`: WARN -> **PASS** (lat_max 0.330 -> 0.071 m; buf=0.00 m)
- `compound_edge_cases_0012`: WARN -> **PASS** (lat_max 0.421 -> 0.266 m; buf=0.25 m)
- `compound_edge_cases_0013`: WARN -> **PASS** (lat_max 0.556 -> 0.341 m; buf=0.25 m)
- `compound_edge_cases_0016`: WARN -> **PASS** (lat_max 0.416 -> 0.257 m; buf=0.25 m)
- `compound_edge_cases_0023`: WARN -> **PASS** (lat_max 0.447 -> 0.283 m; buf=0.25 m)
- `compound_edge_cases_0028`: WARN -> **PASS** (lat_max 0.549 -> 0.280 m; buf=0.25 m)
- `mount_tilt_offset_sweep_0033`: WARN -> **PASS** (lat_max 0.241 -> 0.049 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0035`: WARN -> **PASS** (lat_max 0.350 -> 0.049 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0036`: WARN -> **PASS** (lat_max 0.316 -> 0.016 m; buf=0.00 m)
- `compound_edge_cases_0036`: WARN -> **PASS** (lat_max 0.479 -> 0.269 m; buf=0.25 m)
- `mount_tilt_offset_sweep_0045`: WARN -> **PASS** (lat_max 0.355 -> 0.060 m; buf=0.00 m)
- `compound_edge_cases_0045`: WARN -> **PASS** (lat_max 0.583 -> 0.373 m; buf=0.25 m)
- `compound_edge_cases_0049`: WARN -> **PASS** (lat_max 0.379 -> 0.217 m; buf=0.25 m)
- `mount_tilt_offset_sweep_0053`: WARN -> **PASS** (lat_max 0.259 -> 0.050 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0055`: WARN -> **PASS** (lat_max 0.293 -> 0.056 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0056`: WARN -> **PASS** (lat_max 0.274 -> 0.062 m; buf=0.00 m)
- `compound_edge_cases_0056`: WARN -> **PASS** (lat_max 0.437 -> 0.235 m; buf=0.25 m)
- `mount_tilt_offset_sweep_0057`: WARN -> **PASS** (lat_max 0.324 -> 0.059 m; buf=0.00 m)
- `compound_edge_cases_0058`: WARN -> **PASS** (lat_max 0.507 -> 0.198 m; buf=0.25 m)
- `mount_tilt_offset_sweep_0059`: WARN -> **PASS** (lat_max 0.293 -> 0.058 m; buf=0.00 m)
- `mount_tilt_offset_sweep_0061`: WARN -> **PASS** (lat_max 0.304 -> 0.046 m; buf=0.00 m)
- `compound_edge_cases_0061`: WARN -> **PASS** (lat_max 0.529 -> 0.279 m; buf=0.25 m)
