# Heliora Simulation Validation Report — `feature/laneless`

- **Timestamp**: 2026-12-27T16:43:52+00:00
- **Commit**: `327119ff3` — Add AARCH64_BUILD_REPORT.md for the comma four native prebuilt
- **Fidelity**: 100 Hz closed-loop Tesla Model Y bicycle/actuator plant + 20 Hz synthetic perception/mount/BSM frontend driving real openpilot controls (LatControlAngle, LongControl, clip_curvature, CurveSpeed, DesireHelper) and real opendbc Tesla CarController (apply_steer_angle_limits_vm + CANPacker); no GPU/OpenGL modeld vision.
- **2026 Model Y Juniper AWD EPS FW Recognized**: `True`
- **Detected Branch Features**: openpilot.selfdrive.modeld.lateral_offset.LateralBufferController, openpilot.selfdrive.modeld.lateral_offset.CameraOffsetHelper, openpilot.selfdrive.heliora.uae
- **CameraOffset Support**: `True` | **Lateral Buffer Hook**: `True`
- **Summary**: **36 PASS**, **0 WARN**, **1 FAIL** / 37 scenarios (runtime: 47.90 s)

## Scenario Results

| Scenario | Speed (km/h) | Lat Dev RMS (m) | Lat Dev Max (m) | Lane Dep. | Lat Jerk RMS (m/s³) | Diseng. | Min Gap (m) | Status | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| `straight_60` | 60 | 0.016 | 0.085 | 0 | 0.004 | 0 | — | **PASS** | OK |
| `straight_100` | 100 | 0.016 | 0.086 | 0 | 0.004 | 0 | — | **PASS** | OK |
| `straight_120` | 120 | 0.017 | 0.087 | 0 | 0.004 | 0 | — | **PASS** | OK |
| `gentle_curve_100` | 100 | 0.188 | 0.231 | 0 | 0.220 | 0 | — | **PASS** | OK |
| `sharp_curve_60` | 60 | 0.098 | 0.134 | 0 | 0.252 | 0 | — | **PASS** | OK |
| `mount_tilt_in_range` | 100 | 0.029 | 0.055 | 0 | 0.002 | 0 | — | **PASS** | OK |
| `mount_tilt_extreme` | 100 | 1.904 | 1.975 | 1 | 0.076 | 0 | — | **FAIL** | lane_departures=1; lat_dev_max 1.975 m > 0.45 m |
| `mount_lateral_offset` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK |
| `adjacent_left_close` | 100 | 0.194 | 0.250 | 0 | 0.025 | 0 | 1.26 | **PASS** | buf=0.25m, steady_gap=1.48m |
| `adjacent_right_close` | 100 | 0.193 | 0.250 | 0 | 0.025 | 0 | 1.26 | **PASS** | buf=0.25m, steady_gap=1.48m |
| `adjacent_both_boxed` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 1.31 | **PASS** | OK |
| `cut_in_braking` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 7.06 | **PASS** | OK |
| `lead_hard_braking` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 16.23 | **PASS** | OK |
| `roundabout_curve` | 32 | 0.104 | 0.271 | 0 | 0.667 | 0 | — | **PASS** | OK |
| `lane_change_left` | 100 | 0.017 | 0.113 | 0 | 0.280 | 0 | — | **PASS** | OK |
| `lane_change_blocked_bsm` | 100 | 0.226 | 0.250 | 0 | 0.018 | 0 | 1.71 | **PASS** | buf=0.25m, steady_gap=1.93m |
| `nolines_straight` | 100 | 0.016 | 0.086 | 0 | 0.004 | 0 | — | **PASS** | OK |
| `nolines_curve` | 100 | 0.188 | 0.229 | 0 | 0.220 | 0 | — | **PASS** | OK |
| `faded_30` | 100 | 0.016 | 0.086 | 0 | 0.004 | 0 | — | **PASS** | OK |
| `faded_60` | 100 | 0.016 | 0.086 | 0 | 0.004 | 0 | — | **PASS** | OK |
| `faded_90` | 100 | 0.016 | 0.086 | 0 | 0.004 | 0 | — | **PASS** | OK |
| `lines_disappear_mid_curve` | 100 | 0.188 | 0.229 | 0 | 0.221 | 0 | — | **PASS** | OK |
| `sand_over_lines` | 100 | 0.016 | 0.085 | 0 | 0.005 | 0 | — | **PASS** | OK |
| `clear_construction_shift` | 80 | 0.124 | 0.450 | 0 | 0.233 | 0 | — | **PASS** | OK |
| `construction_shift` | 80 | 0.125 | 0.453 | 0 | 0.233 | 0 | — | **PASS** | OK |
| `clear_residential_parked` | 40 | 0.017 | 0.084 | 0 | 0.004 | 0 | 1.42 | **PASS** | OK |
| `clear_merge` | 80 | 0.146 | 0.249 | 0 | 0.028 | 0 | 1.75 | **PASS** | buf=0.25m, steady_gap=1.75m |
| `straight_40` | 40 | 0.017 | 0.084 | 0 | 0.004 | 0 | — | **PASS** | OK |
| `unmarked_residential_parked` | 40 | 0.016 | 0.083 | 0 | 0.004 | 0 | 1.42 | **PASS** | OK |
| `desert_soft_edges` | 80 | 0.016 | 0.084 | 0 | 0.004 | 0 | — | **PASS** | OK |
| `night_unmarked` | 70 | 0.015 | 0.084 | 0 | 0.004 | 0 | — | **PASS** | OK |
| `roundabout_unmarked` | 32 | 0.105 | 0.272 | 0 | 0.667 | 0 | — | **PASS** | OK |
| `merge_nolines` | 80 | 0.146 | 0.249 | 0 | 0.028 | 0 | 1.75 | **PASS** | buf=0.25m, steady_gap=1.75m |
| `nolines_mount_tilt` | 100 | 0.029 | 0.056 | 0 | 0.007 | 0 | — | **PASS** | OK |
| `faded_mount_tilt` | 100 | 0.029 | 0.056 | 0 | 0.007 | 0 | — | **PASS** | OK |
| `nolines_adjacent_left` | 100 | 0.194 | 0.254 | 0 | 0.025 | 0 | 1.26 | **PASS** | buf=0.25m, steady_gap=1.49m |
| `route_replay_60s` | 120 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (max_steer_rate=32.2 deg/s, CAN=5100) |

