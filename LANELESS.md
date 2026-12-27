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

## Controls sim (line probabilities only)

The first 16/16 table only lowers the line probabilities fed to the controls sim. Those ratios near 1.00 are expected: the plant still tracks road-centre truth. That test does **not** show whether the driving model still finds the path when paint is gone.

## Vision-level model test

`driving_supercombo.onnx` was run on CPU with onnxruntime. comma2k19 `Example_1` segment `40` (1200 frames, GNSS `global_pose`) plus 16 public BDD100K validation stills from the Hugging Face `dgural/bdd100k` mirror. Mapillary needs a login. OpenDV-YouTube clips were not downloaded. DrivingDojo videos on Hugging Face are not readable without accepting gated access.

Paired degradations on the same frames: paint fade 30/60/90%, full erase, sand overlay, night gamma (`I' = 255*(I/255)^2.4*0.28`). Path error is metres of lateral error vs GNSS future trajectory at 10/20/40 m. Road departure uses the model's predicted road edges.

### comma2k19 vs GNSS (n=29 frames, stride 8)

Clear-frame GT error: **0.089 / 0.179 / 0.350 m** at 10/20/40 m.

| Condition | Err 10 m | Err 20 m | Err 40 m | Ratio 10/20/40 | Road departures |
|---|---:|---:|---:|---|---:|
| clear | 0.089 | 0.179 | 0.350 | 1.00 / 1.00 / 1.00 | 0% |
| fade_30 | 0.089 | 0.180 | 0.350 | 1.01 / 1.01 / 1.00 | 0% |
| fade_60 | 0.092 | 0.185 | 0.360 | 1.04 / 1.03 / 1.03 | 0% |
| fade_90 | 0.097 | 0.194 | 0.372 | 1.09 / 1.08 / 1.06 | 0% |
| erase_100 | 0.094 | 0.189 | 0.364 | 1.06 / 1.05 / 1.04 | 0% |
| sand | 0.102 | 0.205 | 0.397 | 1.14 / 1.14 / 1.13 | 0% |
| night | 0.106 | 0.219 | 0.455 | 1.19 / **1.22** / **1.30** | 0% |

Paint fade, full erase, and sand stayed within 20% of clear-frame GT error. **Night exceeded 20% at 20 m and 40 m.** The stock model still kept the path inside the predicted road edges on this highway clip.

### Night inference-side tries (same frames)

| Stabiliser | Err 10/20/40 m | Ratio 10/20/40 |
|---|---|---|
| raw night model path | 0.106 / 0.219 / 0.455 | 1.19 / 1.22 / 1.30 |
| temporal smooth + road-edge/lead blend + curvature-rate cap | 0.128 / 0.246 / 0.492 | 1.44 / 1.37 / 1.41 |
| stronger road-edge blend (0.40) | 0.212 / 0.317 / 0.563 | 2.38 / 1.77 / 1.61 |

Night road edges shrink and bias the path, so blending toward them made GT error worse. The kept inference path is the raw model path. Night is still outside 20%. Training up-weighting stays in `training/config/laneless_sampling.yaml`.

### BDD100K stills (no future GNSS)

Error below is the lateral shift of the predicted path versus the same still with no degradation. Clear error is 0 by construction.

| Condition | Shift 10 m | Shift 20 m | Shift 40 m | Road departures |
|---|---:|---:|---:|---:|
| fade_30 | 0.002 | 0.007 | 0.025 | 0% |
| fade_60 | 0.004 | 0.010 | 0.041 | 0% |
| fade_90 | 0.006 | 0.019 | 0.071 | 0% |
| erase_100 | 0.006 | 0.022 | 0.090 | 0% |
| sand | 0.009 | 0.028 | 0.149 | 0% |
| night | 0.007 | 0.026 | 0.151 | 0% |

Night and sand move the still-image path by about 0.15 m at 40 m. That is a real model shift, but there is no GNSS truth on these stills.

Because night GT error on comma2k19 is >20% at 20 m and 40 m, `training/config/laneless_sampling.yaml` now up-weights night frames and lists the exact clips above for the training run.

## Detection range and speed governor

Measured with `driving_supercombo.onnx` on CPU:

- comma2k19 day: moving lead tracked at 74–90 m, probability > 0.92
- comma2k19 night: same lead near 100 m, probability 0.03–0.18 (not reliable)
- BDD100K night stills: leads at 33–52 m, probability typically 0.20–0.34
- the driving model has no pedestrian class; the sim night pedestrian range is 32 m

Governor ranges used: day stationary 80 m, night stationary 40 m, day pedestrian 48 m, night pedestrian 28 m. Stopping distance includes 0.35 s latency. Day stationary governor speed is **78 km/h**. Night crossing cap is **26 km/h**, and the car stops short of the crossing.

Stock Tesla AEB stays enabled: `carstate` still sets `stockAeb` from `DAS_aebEvent`, and panda still treats `AEB_ACTIVE` as stock AEB and blocks openpilot from sending AEB events. DAS FCW/AEB are extra brake triggers only.

## Longitudinal collision re-run

Fixes are on `feature/longitudinal-safety`:
- `efa280fbc349bb8b767aeec5518c230ab4c18252` governor and stationary pre-brake
- `bb790237506cbc3078ba5f62bec4ce921eaded53` night crossing stop-short

A temporary merge with latest `feature/fsd-parity` (`2e92601a1`) conflicts in the sim harness files, so the collision re-run used the safety branch that owns the longitudinal fixes. Perception: realistic.

| Scenario | Result | Gap | Notes |
|---|---|---:|---|
| aggressive_cut_ins_0001 | PASS | 8.15 m | Safety brake |
| pedestrians_and_urban_0001 | PASS | 4.89 m | Pedestrian lead |
| aggressive_cut_ins_0002 | PASS | 20.10 m | Safety brake |
| stalled_and_lead_braking_0004 | PASS | 11.36 m | Governor started the car at the day stationary cap, not 91 km/h |
| pedestrians_and_urban_0004 | PASS | 3.59 m | Pedestrian lead |
| xosc_dubai_night_pedestrian | PASS | 57.37 m | Night crossing stop-short |
| xosc_uae_highway_cut_in | PASS | 27.38 m | Safety brake |
| mount_tilt_extreme | FAIL | — | Lateral departure at +15 deg pitch. Not a longitudinal case. |

**91 km/h with the stalled car first seen at 94.5 m is physically impossible to stop.** With 0.35 s latency the stop distance is about 101 m. The governor does not invent stopping distance. It keeps speed at or below 78 km/h so that stop distance fits inside the measured day stationary range. If a drive is already at 91 km/h when the car first appears at 94.5 m, contact cannot be avoided by braking.

## Controls sim (original laneless suite)

Controls-level 100 Hz Tesla Model Y plant driving real openpilot/opendbc controls. Vision-in-the-loop (`cloud/vision-sim`) can fade markings in RGB, but this VM has no NVIDIA GPU / MetaDrive; the first degraded suite only changed line probabilities.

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
- Controls laneless eval: 16/16 PASS (probability-only; not a vision test).
- Vision-level model eval: paint fade/erase/sand within 20% of comma2k19 GT error; raw night **22% @ 20 m and 30% @ 40 m**. Inference stabilisers made night worse.
- Collision re-run on `feature/longitudinal-safety` `bb7902375`: 7/7 longitudinal scenarios PASS. `mount_tilt_extreme` still FAIL.
- Full sim suite: 36/37 PASS (`mount_tilt_extreme` FAIL, pre-existing).
- Process replay TESLA vs comma.ai refs (`8acf040`): `controlsd`, `plannerd`, `lagd` matched; `card` reported `carState.canValid` / `valid` diffs. Heliora `card` already diverged from those comma refs (UAE DAS decode). This branch adds optional DAS_road / DAS_status2 reads on the same parser.

## How to re-run

```bash
PYTHONPATH=$PWD:$PWD/opendbc_repo .venv/bin/python -m pytest -q \
  openpilot/selfdrive/heliora/test_laneless.py \
  openpilot/selfdrive/modeld/tests/test_lateral_offset.py
PYTHONPATH=$PWD:$PWD/opendbc_repo .venv/bin/python tools/heliora_sim/laneless_eval.py
PYTHONPATH=$PWD:$PWD/opendbc_repo .venv/bin/python tools/heliora_sim/vision_laneless_eval.py \
  --comma-root /tmp/heliora-vision-data/comma2k19 --bdd-root /tmp/heliora-vision-data/bdd
PYTHONPATH=$PWD:$PWD/opendbc_repo .venv/bin/python tools/heliora_sim/runner.py \
  --branch feature/laneless --target-repo $PWD --out-dir sim_reports
```
