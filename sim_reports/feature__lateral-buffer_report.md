# Heliora Simulation Validation Report — `feature/lateral-buffer`

- **Timestamp**: 2026-12-27T16:57:53+04:00
- **Commit**: `a04d145` — Add CameraOffset and adjacent-vehicle HelioraLateralBuffer behind Params
- **Fidelity**: 100 Hz closed-loop Tesla Model Y bicycle/actuator plant + 20 Hz synthetic perception/mount/BSM frontend driving real openpilot controls (LatControlAngle, LongControl, clip_curvature, CurveSpeed, DesireHelper) and real opendbc Tesla CarController (apply_steer_angle_limits_vm + CANPacker); no GPU/OpenGL modeld vision.
- **2026 Model Y Juniper AWD EPS FW Recognized**: `True`
- **Detected Branch Features**: openpilot.selfdrive.modeld.lateral_offset.LateralBufferController, openpilot.selfdrive.modeld.lateral_offset.CameraOffsetHelper
- **CameraOffset Support**: `True` | **Lateral Buffer Hook**: `True`
- **Summary**: **19 PASS**, **0 WARN**, **3 FAIL** / 22 scenarios (runtime: 4.73 s)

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
| `adjacent_right_close` | 100 | 0.194 | 0.250 | 0 | 0.025 | 0 | 1.26 | **PASS** | buf=0.25m, steady_gap=1.48m |
| `adjacent_both_boxed` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 1.31 | **PASS** | OK |
| `cut_in_braking` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 7.06 | **PASS** | OK |
| `lead_hard_braking` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 16.23 | **PASS** | OK |
| `roundabout_curve` | 32 | 0.104 | 0.271 | 0 | 0.667 | 0 | — | **PASS** | OK |
| `lane_change_left` | 100 | 0.017 | 0.113 | 0 | 0.280 | 0 | — | **PASS** | OK |
| `lane_change_blocked_bsm` | 100 | 0.226 | 0.250 | 0 | 0.018 | 0 | 1.71 | **PASS** | buf=0.25m, steady_gap=1.93m |
| `multicam_close_adjacent_scaled` | 100 | 0.207 | 0.250 | 0 | 0.033 | 0 | 0.92 | **PASS** | buf=0.25m, steady_gap=1.05m |
| `multicam_far_adjacent_no_overreact` | 100 | 0.179 | 0.250 | 0 | 0.031 | 0 | 2.13 | **PASS** | buf=0.25m, steady_gap=2.22m |
| `multicam_lc_fast_rear_approacher` | 100 | 0.019 | 0.104 | 0 | 0.349 | 0 | 0.22 | **FAIL** | lane change occurred despite blocked target lane |
| `multicam_dropout_latency_fallback` | 100 | 0.189 | 0.250 | 0 | 0.029 | 0 | 1.16 | **PASS** | buf=0.25m, steady_gap=1.28m |
| `multicam_mount_tilt_rescue` | 100 | 3.751 | 3.911 | 1 | 0.430 | 0 | — | **FAIL** | lane_departures=1; lat_dev_max 3.911 m > 0.45 m |
| `route_replay_60s` | 120 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (max_steer_rate=32.2 deg/s, CAN=5100) |

