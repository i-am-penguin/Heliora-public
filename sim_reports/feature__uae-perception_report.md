# Heliora Simulation Validation Report — `feature/uae-perception`

- **Timestamp**: 2026-12-27T17:02:23+04:00
- **Commit**: `87be5d5` — Heliora UAE sign & road perception: bilingual sign recognition/fusion, UAE rule engine, OSM UAE index, 3090 ONNX pipeline
- **Fidelity**: 100 Hz closed-loop Tesla Model Y bicycle/actuator plant + 20 Hz synthetic perception/mount/BSM frontend driving real openpilot controls (LatControlAngle, LongControl, clip_curvature, CurveSpeed, DesireHelper) and real opendbc Tesla CarController (apply_steer_angle_limits_vm + CANPacker); no GPU/OpenGL modeld vision.
- **2026 Model Y Juniper AWD EPS FW Recognized**: `True`
- **Detected Branch Features**: openpilot.selfdrive.heliora.uae, openpilot.selfdrive.heliora.uae_signs, openpilot.selfdrive.heliora.uae_rules
- **CameraOffset Support**: `False` | **Lateral Buffer Hook**: `False`
- **Summary**: **23 PASS**, **1 WARN**, **3 FAIL** / 27 scenarios (runtime: 6.99 s)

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
| `multicam_close_adjacent_scaled` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 0.83 | **PASS** | OK |
| `multicam_far_adjacent_no_overreact` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 2.13 | **PASS** | OK |
| `multicam_lc_fast_rear_approacher` | 100 | 0.019 | 0.104 | 0 | 0.349 | 0 | 0.22 | **FAIL** | lane change occurred despite blocked target lane |
| `multicam_dropout_latency_fallback` | 100 | 0.000 | 0.000 | 0 | 0.000 | 0 | 1.16 | **PASS** | OK |
| `multicam_mount_tilt_rescue` | 100 | 3.751 | 3.911 | 1 | 0.430 | 0 | — | **FAIL** | lane_departures=1; lat_dev_max 3.911 m > 0.45 m |
| `route_replay_60s` | 120 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (max_steer_rate=32.2 deg/s, CAN=5100) |
| `uae_fog_vms_80kph` | 120 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (fog VMS 80 fused over CAN 120 -> final 80.0 km/h) |
| `uae_dubai_school_zone_30kph` | 60 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (Dubai 2027 school zone 30 km/h enforced -> final 30.0 km/h) |
| `uae_roundabout_yield_left` | 55 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (Art.6 left-priority yield: slowed to 0.0 km/h, then proceeded at 25.0 km/h) |
| `uae_tunnel_no_lane_change` | 75 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (tunnel lane-change inhibited; final |d|=0.000 m) |
| `uae_e311_100kph_and_2027_rules` | 120 | 0.000 | 0.000 | 0 | 0.000 | 0 | — | **PASS** | OK (E311 100 km/h corridor enforced -> 100.0 km/h; 2027 right-overtake blocked) |

