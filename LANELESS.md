# Heliora laneless / faded-line steering

Heliora keeps steering when painted lane lines are missing, faded, sand-covered, conflicting, or only visible at night. The driving model's predicted path remains the steering source. Features that previously required confident `laneLines` now fall back to road edges, Tesla DAS CAN, adjacent-vehicle tracks, and the model path, weighted by confidence. Lateral control is never switched off just because lines are gone.

This branch is `feature/laneless`, based on `cloud/aarch64-src`. No new cameras, cables, or hardware.

## Steering source (audit)

Stock openpilot 1.0 is already laneless at the control loop:

- `modeld.get_action_from_model` computes `desiredCurvature` from the model plan (`get_curvature_from_plan`) or the action head.
- `controlsd` applies `modelV2.action.desiredCurvature`.
- Painted lines are **not** an input to that curvature.

`calibrationd` estimates mount rpy from `cameraOdometry` only. It does not subscribe to `modelV2` or lane lines. Mount robustness therefore does not depend on paint.

## Features that read lane lines / road edges

| Feature | What it read | Failure mode without lines | Fix |
|---|---|---|---|
| Lateral buffer (`HelioraLateralBuffer`) | Opposite `laneLineProbs >= 0.5` required | Buffer returned 0 whenever the opposite line was weak | Fuse road edges, adjacent vehicles, and a default corridor around the model path. Buffer still shifts up to 0.25 m. |
| Multi-cam fusion | Comma lane lines + repeater markings; lane-center correction | Correction needed both comma lines | If comma lines are weak, use repeater centre vs the model path. If repeaters see no markings, correction stays 0 and the model path continues. Lane confidence floors at 0.40 from path/edges. |
| UAE keep-right hint | Right lane line + outer line | Hint suppressed when the right line was weak | Outer line, wide road edge, or an adjacent vehicle to the right can still indicate a right-hand lane. Display only. |
| UAE lane-discipline rules | `lane_to_right` boolean | Same as keep-right | Same fallback via `lane_exists_to_right`. |
| LDW | Visible left/right lines | No warning without paint | Uses the fused corridor; Tesla `DAS_laneDepartureWarning` can still raise LDW. LDW does not disable lateral control. |
| CameraOffset | Ground-plane shear | Independent of lines | Unchanged. |
| Mount calibration | cameraOdometry | Independent of lines | Unchanged. Confirmed on this branch and on `feature/mount-robust`. |

CAN vision fusion (`cloud/tesla-can-vision`) and side fusion (`cloud/side-fusion`) are **not merged** onto `cloud/aarch64-src`. Their lane-line readers were audited on those branches: side fusion already falls back when markings are missing; CAN vision uses BSM/LDW/SCA, not painted geometry. This branch applies the same degrade-gracefully rule to the multi-cam fusion that *is* on `cloud/aarch64-src`.

## Tesla CAN used when paint is gone

From `opendbc` `tesla_model3_party.dbc` (2026 Model Y):

| Message | ID | Signals used |
|---|---|---|
| `DAS_road` | 0x25D / 605 | `DAS_stopLineDist`, `DAS_trafficLightColor` (no lane polynomial on Model 3/Y) |
| `DAS_status` | 0x39B / 923 | BSM, LDW, side-collision warning |
| `DAS_status2` | 0x389 / 905 | `DAS_ppOffsetDesiredRamp` |

`DAS_lanes` (0x239) exists only on the older Model S/X `tesla_can.dbc` and is not on the Juniper party bus. No extra harness is required; the comma Tesla harness already sees the Autopilot party bus.

## Lateral buffer with no lines

`LateralBufferController` still needs a threat (BSM or multi-cam gap) and still refuses to shift when both sides are occupied, during a lane change, or below 40 km/h. When the opposite painted line is weak it uses the fused opposite bound (road edge, adjacent vehicle, or ~1.83 m path half-width) and still clamps to road-edge clearance.

Sim: `nolines_adjacent_left` held a 0.25 m buffer and matched the clear-line adjacent RMS (ratio 1.00).

## Sims

Controls-level 100 Hz Tesla Model Y plant driving real openpilot/opendbc controls. Vision-in-the-loop (`cloud/vision-sim`) can fade markings in RGB, but this VM has no NVIDIA GPU / MetaDrive; degraded scenes were run as synthetic line-probability + perception-noise on the existing sim stack.

Target: no-line and faded lateral RMS within 20% of the paired clear-line scene, zero departures.

| Scenario | Clear pair | Lat RMS (m) | Clear RMS (m) | Ratio | Jerk RMS | Departures | Status |
|---|---|---:|---:|---:|---:|---:|:---:|
| nolines_straight | straight_100 | 0.016 | 0.016 | 0.97 | 0.004 | 0 | PASS |
| nolines_curve | gentle_curve_100 | 0.188 | 0.188 | 1.00 | 0.220 | 0 | PASS |
| faded_30 | straight_100 | 0.016 | 0.016 | 0.97 | 0.004 | 0 | PASS |
| faded_60 | straight_100 | 0.016 | 0.016 | 0.99 | 0.004 | 0 | PASS |
| faded_90 | straight_100 | 0.016 | 0.016 | 1.00 | 0.004 | 0 | PASS |
| lines_disappear_mid_curve | gentle_curve_100 | 0.188 | 0.188 | 1.00 | 0.221 | 0 | PASS |
| sand_over_lines | straight_100 | 0.016 | 0.016 | 0.96 | 0.005 | 0 | PASS |
| construction_shift | clear_construction_shift | 0.125 | 0.124 | 1.01 | 0.233 | 0 | PASS |
| unmarked_residential_parked | clear_residential_parked | 0.016 | 0.017 | 0.96 | 0.004 | 0 | PASS |
| desert_soft_edges | straight_100 | 0.016 | 0.016 | 0.96 | 0.004 | 0 | PASS |
| night_unmarked | straight_100 | 0.015 | 0.016 | 0.95 | 0.004 | 0 | PASS |
| roundabout_unmarked | roundabout_curve | 0.105 | 0.104 | 1.01 | 0.667 | 0 | PASS |
| merge_nolines | clear_merge | 0.146 | 0.146 | 1.00 | 0.028 | 0 | PASS |
| nolines_mount_tilt | mount_tilt_in_range | 0.029 | 0.029 | 0.99 | 0.007 | 0 | PASS |
| faded_mount_tilt | mount_tilt_in_range | 0.029 | 0.029 | 0.99 | 0.007 | 0 | PASS |
| nolines_adjacent_left | adjacent_left_close | 0.194 | 0.194 | 1.00 | 0.025 | 0 | PASS |

**16 / 16 laneless scenarios PASS.** Zero departures, zero disengagements.

Full validation suite (`tools/heliora_sim/runner.py`): **36 PASS, 1 FAIL / 37**. The FAIL is the pre-existing `mount_tilt_extreme` case (+15 deg pitch, beyond the calibration envelope), not a laneless scene.

Full-coverage batch (`--count 48 --backend controls`): **78 PASS, 2 WARN, 8 FAIL / 88**. `lane_marking_wear` was 4/4 PASS. Remaining FAILs are longitudinal collisions (cut-in, pedestrian, stalled lead, OpenSCENARIO) and `mount_tilt_extreme`. Those are outside the laneless lateral target.

## Training hand-off (do not run a huge job)

Sampling config for the fine-tune pipeline on `cloud/training-run`:

- `training/config/laneless_sampling.yaml`
- `training/data/laneless_sampling.py`

It up-weights laneless/faded segments from comma2k19, OpenDV-YouTube, DrivingDojo, NVIDIA PhysicalAI-AV, and BDD100K, and enables synthetic line-fading. Fine-tune public Scarab / `driving_supercombo.onnx` weights only.

## Tests run on this VM

- Unit: `test_laneless.py`, `test_uae.py`, `test_uae_perception.py`, `test_lateral_offset.py`, `test_multicam.py`, `test_sim_full.py` — 90 passed.
- Laneless eval: 16/16 PASS.
- Full sim suite: 36/37 PASS (`mount_tilt_extreme` FAIL, pre-existing).
- Process replay TESLA vs comma.ai refs (`8acf040`): `controlsd`, `plannerd`, `lagd` matched; `card` reported `carState.canValid` / `valid` diffs. Heliora `card` already diverged from those comma refs (UAE DAS decode). This branch adds optional DAS_road / DAS_status2 reads on the same parser.

## How to re-run

```bash
PYTHONPATH=$PWD:$PWD/opendbc_repo .venv/bin/python -m pytest -q \
  openpilot/selfdrive/heliora/test_laneless.py \
  openpilot/selfdrive/modeld/tests/test_lateral_offset.py
PYTHONPATH=$PWD:$PWD/opendbc_repo .venv/bin/python tools/heliora_sim/laneless_eval.py
PYTHONPATH=$PWD:$PWD/opendbc_repo .venv/bin/python tools/heliora_sim/runner.py \
  --branch feature/laneless --target-repo $PWD --out-dir sim_reports
```
