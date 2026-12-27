# Heliora Simulation Validation Report — `cloud/build-merge`

- **Timestamp**: 2026-12-27T13:44:55+00:00
- **Commit**: `5a31d6f47` — Fix Params defaults and tests after Heliora merge
- **Fidelity**: 100 Hz closed-loop Tesla Model Y bicycle/actuator plant + 20 Hz synthetic perception/mount/BSM frontend driving real openpilot controls (LatControlAngle, LongControl, clip_curvature, CurveSpeed, DesireHelper) and real opendbc Tesla CarController (apply_steer_angle_limits_vm + CANPacker); no GPU/OpenGL modeld vision.
- **2026 Model Y Juniper AWD EPS FW Recognized**: `True`
- **Detected Branch Features**: openpilot.selfdrive.modeld.lateral_offset.LateralBufferController, openpilot.selfdrive.modeld.lateral_offset.CameraOffsetHelper, openpilot.selfdrive.heliora.uae, openpilot.selfdrive.heliora.uae_signs, openpilot.selfdrive.heliora.uae_rules, openpilot.system.heliora_multicam.fusion.MultiCamFusionEngine
- **CameraOffset Support**: `True` | **Lateral Buffer Hook**: `True`
- **Summary**: **25 PASS**, **1 WARN**, **1 FAIL** / 27 scenarios (runtime: 5.64 s)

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
| `multicam_close_adjacent_scaled` | 100 | 0.176 | 0.242 | 0 | 0.041 | 0 | 0.83 | **PASS** | buf=0.25m, steady_gap=0.92m |
| `multicam_far_adjacent_no_overreact` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 2.13 | **PASS** | OK |
| `multicam_lc_fast_rear_approacher` | 100 | 0.025 | 0.064 | 0 | 0.038 | 0 | 1.71 | **PASS** | buf=0.12m, steady_gap=1.72m |
| `multicam_dropout_latency_fallback` | 100 | 0.164 | 0.241 | 0 | 0.052 | 0 | 1.16 | **PASS** | buf=0.25m, steady_gap=1.28m |
| `multicam_mount_tilt_rescue` | 100 | 0.453 | 0.469 | 0 | 0.015 | 0 | — | **WARN** | lat_dev_max 0.469 m > 0.45 m |
| `route_replay_60s` | 120 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (max_steer_rate=32.2 deg/s, CAN=5100) |
| `uae_fog_vms_80kph` | 120 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (fog VMS 80 fused over CAN 120 -> final 80.0 km/h) |
| `uae_dubai_school_zone_30kph` | 60 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (Dubai 2027 school zone 30 km/h enforced -> final 30.0 km/h) |
| `uae_roundabout_yield_left` | 55 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (Art.6 left-priority yield: slowed to 0.0 km/h, then proceeded at 25.0 km/h) |
| `uae_tunnel_no_lane_change` | 75 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (tunnel lane-change inhibited; final |d|=0.000 m) |
| `uae_e311_100kph_and_2027_rules` | 120 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (E311 100 km/h corridor enforced -> 100.0 km/h; 2027 right-overtake blocked) |

