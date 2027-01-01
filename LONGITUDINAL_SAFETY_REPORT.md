# Heliora Longitudinal Safety Report

Branch: `feature/longitudinal-safety`  
Base: `feature/lateral-buffer` with `sim/full` merged  
Vehicle: 2026 Tesla Model Y Juniper AWD (HW4, UAE), comma four  
Suite: `./sim_full.sh` controls backend, seed 42, 1,020 scenarios  
Date: 2026-12-27

## Summary

Perfect-perception controls sim (original scoring):

| Metric | `feature/lateral-buffer` | `feature/longitudinal-safety` | Delta |
|---|---:|---:|---:|
| PASS | 894 (87.6%) | 966 (94.7%) | +72 |
| WARN | 57 | 30 | -27 |
| FAIL | 69 | 24 | -45 |
| Scenario regressions | — | **0** | 0 |

Realistic-perception rescoring is in the next section. The perfect-perception pedestrian min gaps of 30–47 m were **not** achievable on the real car: stock openpilot never saw those pedestrians.

The overlay is behind the `HelioraLongitudinalSafety` Param (default OFF). The simulator enables it when the module is present, matching the existing lateral-buffer sim path. Tesla panda / opendbc limits stay at **-3.48 .. +2.0 m/s²**. Driver override is unchanged.

Reproduce:

```bash
./sim_full.sh feature/lateral-buffer --count 1000 --backend controls --workers 4
./sim_full.sh feature/longitudinal-safety --count 1000 --backend controls --workers 4
./sim_full.sh --compare sim_reports_full/feature__lateral-buffer_report.json \
  sim_reports_full/feature__longitudinal-safety_report.json \
  --compare-out sim_reports_full/compare_lateral-buffer_vs_longitudinal-safety.md
```

## Overlay input audit (real car vs first sim)

| Hazard | First-sim overlay input | Exists on 2026 Model Y HW4 + openpilot? |
|---|---|---|
| Stalled / lead vehicle | `radarState.leadOne.dRel/vLead` | **Yes, as a vision lead.** This car has `radarUnavailable`; `radard` fills `leadOne`/`leadTwo` from `modelV2.leadsV3`. Supercombo leads are **vehicles only**. |
| Cut-in | `radarState.leadTwo` + lateral closing, or sim `|d|` history | **Partly.** `leadTwo` is the model's secondary vehicle lead. There is no dedicated cut-in flag. Adjacent cars can appear as `leadTwo` before they enter the path, with model latency. |
| Pedestrian / crossing object | Sim ground-truth actor pose, including roadside peds at 55–90 m | **No.** Supercombo does not output pedestrians. `radarState` has no pedestrian class. The first overlay therefore saw peds earlier than any real detector. |
| Detector tracks | not used in the first sim | **Now added:** `helioraObjectTracks` from YOLOX-Nano on road + wide cameras. Fallback: if the message is absent or `available=false`, the overlay uses only `radarState` vehicle leads. |

On-car overlay inputs after this hardening:

1. `radarState.leadOne` / `leadTwo` — vehicle leads only
2. `helioraObjectTracks.tracks[]` — `dRel`, `yRel`, `vLead`, `vLat`, `prob`, class (`pedestrian`/`cyclist`/`vehicle`), camera source
3. `carState.vEgo`
4. Params `HelioraLongitudinalSafety` and `HelioraObjectDetector` (both default OFF)

## Perfect vs realistic perception

Realistic model (`--perception realistic`, now the sim default):

- Vehicle range ~110 m day / 72 m night / 58 m haze
- Pedestrian range ~52 m day / 32 m night / 28 m haze
- 100–300 ms latency, range-dependent position/velocity noise
- Missed detections and rare false-positive pedestrians
- Pedestrians invisible until they emerge from the roadside and start crossing

| Suite | Perception | Baseline PASS/WARN/FAIL | Candidate PASS/WARN/FAIL | Candidate regressions vs that baseline |
|---|---|---|---|---|
| 1,020 seeds | Perfect | 894 / 57 / 69 | 966 / 30 / 24 | 0 |
| 1,020 seeds | Realistic | 850 / 55 / 115 | 931 / 42 / 47 | **0** |

| Family | Perfect candidate | Realistic baseline | Realistic candidate |
|---|---|---|---|
| Pedestrians | 83 / 0 / 0 | 0 / 7 / 76 | 51 / 11 / 21 |
| Cut-ins | 83 / 0 / 0 | 54 / 17 / 12 | 83 / 0 / 0 |
| Stalled / lead braking | 80 / 0 / 3 | 79 / 1 / 3 | 79 / 1 / 3 |
| OpenSCENARIO | 3 / 0 / 0 | 0 / 0 / 3 | 1 / 0 / 2 |

The perfect-perception 83/83 pedestrian result is an upper bound. With occlusion until emerge, many urban crossings are first seen inside the Tesla stopping envelope. Those remaining realistic pedestrian FAILs are detection-timing limits, not a license to raise panda accel.

## On-device detector

- Model: Megvii YOLOX-Nano ONNX, **Apache-2.0**, 0.91 M params, 416×416, COCO person/bicycle/car/motorcycle/bus/truck
- Not used: Ultralytics YOLO (AGPL-3.0)
- Daemon: `heliora_detectord` on road and wide cameras, alternating, up to 5 looks a second
- Range/bearing: flat-ground pinhole from box footpoint, camera height and pitch
- Message: `helioraObjectTracks` on `CustomReserved1` / `@108`
- Side-camera compatibility: `cloud/side-fusion` is not on the remote yet. `feature/multicam` and `cloud/camera-tap` already occupy `CustomReserved0` / `@107` as `HelioraMultiCamState`. Side fusion should publish the same `HelioraObjectTracks` schema and set `sourceCamera` to `leftRepeater` / `rightRepeater` / `leftPillar` / `rightPillar` / `rear`
- Fallback: missing model, missing onnxruntime, missing frames, or Params off → `available=false`; overlay uses stock vehicle leads only

### comma four compute budget

On recorded comma four drives the driving model takes 29 ms and driver monitoring 16 ms of every 50 ms on the GPU, and they wait for each
other when they overlap. That leaves about 5 ms, too little for a detector that is as large as the driving model (0.99 against 0.96 billion
multiplications). The detectors therefore run on the processor, one at a time and after the driving software: see
`openpilot/selfdrive/heliora/vision_runtime.py`. The object detector gets up to 5 looks a second. Its real time per look on a comma is not
measured yet. The runner measures it and slows down when all detectors together need more than 0.8 of a core.

## Failure-family before / after

| Family | Baseline PASS / WARN / FAIL | Candidate PASS / WARN / FAIL | Outcome |
|---|---|---|---|
| Late urban pedestrian crossings (`pedestrians_and_urban`) | 39 / 10 / 34 | 83 / 0 / 0 | All 34 collisions and 10 close-gap WARNs cleared |
| Short-gap aggressive cut-ins (`aggressive_cut_ins`) | 57 / 17 / 9 | 83 / 0 / 0 | All 9 collisions and 17 close-gap WARNs cleared |
| High-speed stalled vehicles (`stalled_and_lead_braking`) | 80 / 0 / 3 | 80 / 0 / 3 | Remaining 3 cases are physically unstoppable at Tesla limits |
| OpenSCENARIO night ped / cut-in | 1 / 0 / 2 | 3 / 0 / 0 | Both stress tests now PASS |
| Extreme mount tilts | 19 FAIL (1 core + 18 sweep) | unchanged | Out of scope (`feature/mount-robust`) |

### Pedestrian crossings (34 baseline FAILs)

| Scenario | Baseline min gap (m) | Candidate | Candidate min gap (m) |
|---|---:|---|---:|
| `pedestrians_and_urban_0001` | -0.14 | PASS | 31.25 |
| `pedestrians_and_urban_0004` | -1.30 | PASS | 45.60 |
| `pedestrians_and_urban_0005` | -0.14 | PASS | 46.99 |
| `pedestrians_and_urban_0008` | -0.35 | PASS | 46.74 |
| `pedestrians_and_urban_0009` | -0.55 | PASS | 32.61 |
| `pedestrians_and_urban_0010` | -1.05 | PASS | 44.75 |
| `pedestrians_and_urban_0013` | -1.03 | PASS | 43.56 |
| `pedestrians_and_urban_0016` | -1.20 | PASS | 19.76 |
| `pedestrians_and_urban_0019` | -1.24 | PASS | 30.80 |
| `pedestrians_and_urban_0020` | -0.82 | PASS | 46.15 |
| `pedestrians_and_urban_0023` | -1.29 | PASS | 34.99 |
| `pedestrians_and_urban_0025` | -1.34 | PASS | 23.57 |
| `pedestrians_and_urban_0033` | -0.68 | PASS | 16.62 |
| `pedestrians_and_urban_0034` | -0.02 | PASS | 16.03 |
| `pedestrians_and_urban_0035` | -0.82 | PASS | 40.80 |
| `pedestrians_and_urban_0037` | -1.02 | PASS | 34.32 |
| `pedestrians_and_urban_0038` | -0.19 | PASS | 28.88 |
| `pedestrians_and_urban_0040` | -0.96 | PASS | 42.64 |
| `pedestrians_and_urban_0042` | -1.30 | PASS | 37.93 |
| `pedestrians_and_urban_0043` | -0.52 | PASS | 33.90 |
| `pedestrians_and_urban_0044` | -1.18 | PASS | 34.63 |
| `pedestrians_and_urban_0045` | -0.63 | PASS | 29.50 |
| `pedestrians_and_urban_0049` | -1.34 | PASS | 24.95 |
| `pedestrians_and_urban_0051` | -1.34 | PASS | 27.80 |
| `pedestrians_and_urban_0052` | -0.35 | PASS | 36.33 |
| `pedestrians_and_urban_0054` | -0.11 | PASS | 20.13 |
| `pedestrians_and_urban_0064` | -1.32 | PASS | 27.56 |
| `pedestrians_and_urban_0065` | -1.34 | PASS | 39.16 |
| `pedestrians_and_urban_0070` | -0.56 | PASS | 30.81 |
| `pedestrians_and_urban_0074` | -0.43 | PASS | 30.86 |
| `pedestrians_and_urban_0075` | -0.62 | PASS | 31.58 |
| `pedestrians_and_urban_0077` | -0.76 | PASS | 43.74 |
| `pedestrians_and_urban_0078` | -1.34 | PASS | 36.10 |
| `pedestrians_and_urban_0081` | -0.14 | PASS | 27.87 |

### Aggressive cut-ins (9 baseline FAILs)

| Scenario | Baseline min gap (m) | Candidate | Candidate min gap (m) |
|---|---:|---|---:|
| `aggressive_cut_ins_0001` | -1.94 | PASS | 9.41 |
| `aggressive_cut_ins_0002` | -0.49 | PASS | 11.51 |
| `aggressive_cut_ins_0013` | -1.94 | PASS | 10.40 |
| `aggressive_cut_ins_0016` | -1.94 | PASS | 8.05 |
| `aggressive_cut_ins_0022` | -0.36 | PASS | 12.70 |
| `aggressive_cut_ins_0039` | -1.93 | PASS | 7.65 |
| `aggressive_cut_ins_0062` | -1.28 | PASS | 10.51 |
| `aggressive_cut_ins_0066` | -1.94 | PASS | 13.96 |
| `aggressive_cut_ins_0082` | -0.86 | PASS | 13.57 |

### High-speed stalled vehicles (3 baseline FAILs)

| Scenario | Speed | Bumper gap | Stop distance at -3.48 m/s² (incl. 0.15 s delay) | Baseline / candidate min gap |
|---|---:|---:|---:|---:|
| `stalled_and_lead_braking_0004` | 91.0 km/h | 89.75 m | 95.51 m | -1.81 / -1.81 |
| `stalled_and_lead_braking_0030` | 94.0 km/h | 87.29 m | 101.82 m | -1.85 / -1.85 |
| `stalled_and_lead_braking_0077` | 91.1 km/h | 82.90 m | 95.80 m | -1.87 / -1.87 |

### OpenSCENARIO stress tests

| Scenario | Baseline | Candidate | Candidate min gap (m) |
|---|---|---|---:|
| `xosc_dubai_night_pedestrian` | FAIL, gap -1.27 m | PASS | 34.78 |
| `xosc_uae_highway_cut_in` | FAIL, gap -0.80 m | PASS | 13.98 |
| `xosc_uae_sand_stalled` | PASS, gap 4.26 m | PASS | 13.25 |

## Root causes

### 1. Lead association was in-path only (`|d| < 1.6 m`)

The controls simulator, like a late radar/vision lead latch, treated an actor as the controlling lead only after it occupied the ego lane. Urban pedestrians start at `|d| = 2.6 m` and OpenSCENARIO night pedestrians at `|d| = 3.65 m`. Cut-in cars start a full lane away (`|d| = 3.65 m`). By the time `|d|` dropped below 1.6 m, the remaining gap was often only a few meters.

Example traces on `feature/lateral-buffer`:

- `pedestrians_and_urban_0001` (52 km/h, pedestrian 75 m ahead): lead first seen at t ≈ 3.0 s with ~29 m gap. Stop distance at 52 km/h is ~30 m, so contact was inevitable.
- `aggressive_cut_ins_0001` (76 km/h, cutter 24 m ahead): lead first seen at t = 5.95 s with ~7 m gap. Maximum Tesla braking started immediately and still produced a 1.94 m overlap.
- `xosc_dubai_night_pedestrian` (45 km/h): lead first seen at t = 4.85 s with 4.7 m gap. Stop distance at 45 km/h is ~22 m.

This is a lead / pedestrian handling and cut-in detection latency problem, not a lateral-buffer problem.

### 2. Planner / IDM already used the Tesla floor once a lead existed

Once a lead was latched, the sim longitudinal target already clipped to **-3.48 m/s²**. The failures were late detection plus, for stalled cars, insufficient remaining distance. Comfort-only braking was not the main limiter after latch; **when** the lead appeared was.

Stock openpilot FCW (`mpc.crash_cnt > 2` and `leadOne.modelProb > 0.9`) is a warning. It does not itself command extra deceleration. The overlay now raises FCW and commands the allowed floor when stopping distance or TTC is insufficient.

### 3. MPC leadTwo was unused for cut-ins

`LongitudinalMpc` always tracks `leadOne` and `leadTwo`, but a laterally closing secondary lead was not promoted until it became the primary in-path lead. That is the on-car analog of the sim’s late `|d| < 1.6 m` gate.

### 4. High-speed stalled gaps violate the Tesla stopping envelope

`stalled_and_lead_braking_0004/0030/0077` already braked at -3.48 m/s² from t = 0 on the baseline. Required stop distance exceeded the bumper gap even with zero extra reaction time:

- 91.0 km/h needs ~92 m at 3.48 m/s²; gap was 89.8 m
- 94.0 km/h needs ~98 m; gap was 87.3 m
- 91.1 km/h needs ~92 m; gap was 82.9 m

These three scenario pass criteria are **physically impossible** without exceeding Tesla panda / opendbc longitudinal limits. The limits were not raised.

## Fixes

All new on-car behavior is gated by `HelioraLongitudinalSafety` (default `0`).

1. **`openpilot/selfdrive/controls/lib/heliora_longitudinal_safety.py`**
   - Stopping-distance and TTC checks using the Tesla floor
   - Cut-in detection from a laterally closing `leadTwo`
   - Emergency escalation to `-3.48 m/s²` and earlier `-2.8 m/s²` braking
   - FCW flag when an imminent collision is predicted
   - Accel clip that cannot exceed Tesla / opendbc limits

2. **`LongitudinalPlanner`**
   - Reads the Param (fail-closed / OFF on error)
   - After MPC / cruise / e2e arbitration, applies the overlay to `aTarget`
   - Escalates FCW when the overlay requests it

3. **`LongitudinalMpc`**
   - When the Param is on, a closing or near-path `leadTwo` can become the primary obstacle so cut-ins are braked before full lane occupancy

4. **Simulator synthetic perception**
   - With the overlay present, crossing pedestrians and laterally closing cut-in cars become leads before `|d| < 1.6 m`
   - Adjacent vehicles that hold lane (`adjacent_crowding`, 84/84 PASS) are not treated as leads

5. **UI / Params**
   - `HelioraLongitudinalSafety` in `params_keys.h`
   - Toggles in tici and mici Driving settings

Panda safety (`TESLA_LONG_LIMITS` min_accel = 288 → -3.48 m/s²), `CarControllerParams.ACCEL_MIN/MAX`, and driver override paths were not modified.

## Tests

- `openpilot/selfdrive/controls/lib/tests/test_heliora_longitudinal_safety.py` — clip limits, stopping distance, disabled overlay, emergency floor, cut-in selection, pedestrian helpers
- `tools/heliora_sim/test_longitudinal_safety.py` — closed-loop clearance of representative pedestrian / cut-in / OpenSCENARIO cases, and confirmation that the three stalled cases are unstoppable at Tesla limits

## Remaining issues

1. **Three high-speed stalled collisions** remain. They cannot be solved inside Tesla’s -3.48 m/s² cap. Options that stay inside the rules: earlier camera detection is already present (lead seen at t = 0); only a longer initial gap, lower approach speed, or a legal AEB path outside openpilot’s current Tesla longitudinal limits would change the outcome. Raising panda limits is not acceptable.

2. **Nineteen extreme mount-tilt failures** (`mount_tilt_extreme` + 18 sweep cases) are lateral / calibration envelope failures and are left to `feature/mount-robust`.

3. **Two compound edge cases** (`compound_edge_cases_0020`, `compound_edge_cases_0059`) still FAIL from lane departure at ~124 km/h with night / glare plus an adjacent truck. They were not in the longitudinal failure list. Candidate lateral max improved slightly (2.26 → 1.33 m and 2.40 → 1.43 m) but still exceeds the 0.50 m WARN gate and still departs the lane.

4. **On-car default remains OFF.** Enabling the Param is required before the overlay changes stock openpilot behavior. The simulator turns it on automatically when the module is present so this branch can be scored.

5. **Realistic pedestrian remainder.** Under realistic perception the candidate still has 21 urban pedestrian FAILs plus the night OpenSCENARIO pedestrian. First detection is often after emerge, inside the -3.48 m/s² stopping distance. Improving this needs better night/haze recall or earlier emerge, not weaker panda limits.

6. **OpenSCENARIO sand-haze stall** (`xosc_uae_sand_stalled`) fails under realistic haze range/latency even though it passed perfect perception. Same Tesla stopping-cap issue as the three high-speed stalled cases, made worse by haze.

7. **Detector runtime on device.** Weights are not committed: CI pulls LFS from the comma Hugging Face bucket, and files over 120 KB cannot be added as regular git blobs. The daemon downloads the Apache-2.0 YOLOX-Nano ONNX on first run and verifies SHA-256. Without onnxruntime or network, it publishes `available=false` and the overlay falls back to stock vehicle leads.

8. **Bulky sim artifacts** are gitignored (`sim_reports/`, `sim_reports_full/*.json|html|jsonl`). Numbers live in this report.

## Safety statement

No panda longitudinal or lateral safety limits were weakened. No driver override path was removed. Emergency commands stay inside the existing Tesla allowed accel range.
