# Heliora Simulation Validation Report — `feature/uae`

- **Timestamp**: 2026-12-27T16:43:18+04:00
- **Commit**: `31ae0fa` — Heliora UAE localisation: Tesla speed limit decode/display, optional speed-limit cap and conservative curve slowdown (default OFF), metric default, keep-right hint
- **Fidelity**: 100 Hz closed-loop Tesla Model Y bicycle/actuator plant + 20 Hz synthetic perception/mount/BSM frontend driving real openpilot controls (LatControlAngle, LongControl, clip_curvature, CurveSpeed, DesireHelper) and real opendbc Tesla CarController (apply_steer_angle_limits_vm + CANPacker); no GPU/OpenGL modeld vision.
- **2026 Model Y Juniper AWD EPS FW Recognized**: `True`
- **Detected Branch Features**: openpilot.selfdrive.heliora.uae
- **CameraOffset Support**: `False` | **Lateral Buffer Hook**: `False`
- **Summary**: **15 PASS**, **1 WARN**, **1 FAIL** / 17 scenarios (runtime: 3.68 s)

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
| `mount_lateral_offset` | 100 | 0.243 | 0.250 | 0 | 0.006 | 0 | — | **WARN** | lat_dev_max 0.250 m > 0.15 m |
| `adjacent_left_close` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 1.26 | **PASS** | OK |
| `adjacent_right_close` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 1.26 | **PASS** | OK |
| `adjacent_both_boxed` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 1.31 | **PASS** | OK |
| `cut_in_braking` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 7.06 | **PASS** | OK |
| `lead_hard_braking` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 16.23 | **PASS** | OK |
| `roundabout_curve` | 32 | 0.104 | 0.271 | 0 | 0.667 | 0 | — | **PASS** | OK |
| `lane_change_left` | 100 | 0.017 | 0.113 | 0 | 0.280 | 0 | — | **PASS** | OK |
| `lane_change_blocked_bsm` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 1.71 | **PASS** | OK |
| `route_replay_60s` | 120 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (max_steer_rate=32.2 deg/s, CAN=5100) |

