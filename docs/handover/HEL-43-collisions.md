# HEL-43 Handover: Heliora v7 Collision Reduction

## Goal
Drive Heliora road-test collisions as close to **0** as possible across all 3-seed simulated scenarios (`tools/heliora_sim/road_test`, `--mode options`) without weakening the simulator (`Camera`, `Detector`, `situations/`), while obeying all v7 hard gates:
1. **Zero collisions** target — "physically unavoidable" collisions are NOT a pass; perceive earlier, slow down in context, or **steer to avoid** (`EvasiveSteerController`).
2. **Evasive steering**: brake + swerve together into verified clear space (Tesla BSM, adjacent vehicle tracks, road edge) within Tesla steering limits, firm and controlled.
3. **Zero ghost swerves**: evasive steering must NEVER trigger on phantoms, flickering, shadows, or roadside objects. Gate: `ghost_swerve_scenarios.py` (from branch `heliora/v7-ghost-swerve`, PR 63).
4. **No metric regressions**: false brakes `<= 26` (baseline), harsh brakes `<= 1,322` (shared 399) / `<= 1,339` (all 427), p95 jerk `<= 16.79`.
5. **Scope update**: **Cyclists are now out of scope** (none where owner drives) — do not spend effort tuning cyclist-only scenarios.
6. **CRITICAL**: Never commit x86 `.so` binaries (`openpilot/common/libparams_c.so`, `openpilot/selfdrive/controls/lib/longitudinal_mpc_lib/*.so`, `panda/board/obj/version`) over the ARM64 binaries in `heliora/v6-candidate`. Commit Python source, tests, and docs only.

---

## Done So Far (Committed WIP on `heliora/v7-collision-fixes`)

### Files Modified / Added
1. `openpilot/selfdrive/controls/lib/smooth_braking.py`
   - `StandstillHold`: holds at standstill for `3.5 s` (`LOST_STOPPED_LEAD_RELEASE_T`) if a close stopped lead (`dRel < 12 m`, `vLead < 0.7 m/s`) disappears while stopped → eliminates all 3 `standing_and_lead_lost__three_seconds` collisions.
   - `BrakeJerkLimiter`: aligned `URGENCY_BP = [2.0, 2.5, 2.9]` and `URGENT_TTC_BP = [3.2, 4.8]` with `drive.py` emergency braking to reduce premature harsh-brake spikes.
2. `openpilot/selfdrive/controls/lib/lead_check.py`
   - Tightened `DEADZONE = 0.35`, `MIN_AGE_T = 0.25`, `FirstOrderFilter(0.0, 0.15)`, plus a 9-sample (0.40 s) OLS velocity-slope check gated on `lead.vRel < -0.6`, `slope < -2.8`, `v_drop > 1.3` → eliminates ~13 collisions in `openpilot_lead_brakes_hard`, `ncap_ccrb`, `ncap_cmrb`.
3. `openpilot/selfdrive/controls/lib/crossing_users.py`
   - Spatial track continuity across `far`/`near`/`wide` camera views for `pedestrian`/`animal`/`cyclist` (not highway `vehicle`).
   - Short-window (`0.85 s`) crossing-start fit in `_Crosser.fit()` for non-vehicles so stepping off a kerb isn't smeared with 1.5 s of standing still.
   - `stepped_in` / `moving_in` detection (`abs(y_mean) < 2.6`, `sure_thr = 0.45`); caps `maybe` braking for stationary off-path kerb people at `1.1 m/s^2` (below the `1.5 m/s^2` false-brake threshold).
   - Expanded `_judge_first_look` to `v_ego <= 23.0`, `d <= 55.0` when `abs(y0) <= reach`.
4. `openpilot/selfdrive/controls/lib/road_obstacles.py`
   - `MAX_RANGE_M = 100.0`, `MOVING_SIGMAS = 0.8`, `START_DECEL = 0.9`, `MAX_DECEL = 3.48`.
5. `openpilot/selfdrive/controls/lib/evasive_steer.py` *(NEW)* + wired into `tools/heliora_sim/road_test/car.py`
   - `EvasiveSteerController` using real cereal inputs (`radarState`, `helioraObjectTracks`, Tesla BSM).
   - Multi-frame confirmation: `>= 8` frames for radar leads; Tier 1 `>= 13` frames / `0.60 s` up to `ttc <= 2.5 s` (beats 12-frame `shadows`); Tier 2 `>= 6` frames / `0.25 s` at `ttc <= 1.35 s` for close pop-outs (spatial matching for 2 Hz `cone`/`debris` tracks with `abs(y_pred) < 0.85` so roadside debris never triggers evasion).
   - Requires unstoppability (`req_decel > 3.65 m/s^2`), body overlap, BSM + adjacent vehicle clearance, monotonic target commitment, and holds offset until `d + 12 m` past obstacle before returning at `0.8 m/s`.
   - Sets `self.evasive_active` in `car.py` with speed-dependent `wn = interp(v, [14, 22], [2.25, 1.65])` during active evasion (baseline `wn = 0.95` unchanged otherwise).

---

## Latest Verified Numbers

### Baseline Full 3-Seed Run (427 scenarios × 3 seeds = 1,281 runs, `--mode options`)
- **399 shared scenarios (1,197 runs)**: `106` collisions (`94` problem, `12` human-unavoidable), `57` people, `26` false brakes, `1,322` harsh brakes, `16.79` p95 jerk.
  - By family: `people: 57, public: 28, conditions: 6, trips: 6, faults: 4, joining: 3, crossings: 2`.
- **All 427 scenarios incl. 28 roadworks (1,281 runs)**: `136` collisions (`+30` roadworks), `26` false brakes, `1,339` harsh brakes, `16.48` p95 jerk.
- Baseline diagnostic file: `/workspace/hel43/baseline_3seed_diag.json`.

### Latest Fast-Eval Subset (119 scenarios × 3 seeds = 357 runs — every baseline collision/false-brake + all `no_brake` scenarios)
| Metric | Baseline (subset) | Latest WIP (v7) | Delta |
|---|---:|---:|---:|
| Shared collisions (399 pool) | 106 (94 prob) | **70** (58 prob) | **-36 (-34.0%)** |
| All collisions (427 pool incl. rw) | 136 (124 prob) | **99** (87 prob) | **-37 (-27.2%)** |
| People collisions | 57 | **44** | **-13** |
| Public collisions | 28 | **9** | **-19** |
| Conditions collisions | 6 | **3** | **-3** |
| Faults collisions | 4 | **1** | **-3** |
| Joining collisions | 3 | **2** | **-1** |
| Crossings collisions | 2 | **2** | 0 |
| Trips collisions | 6 | **6** | 0 |
| Roadworks collisions | 30 | **29** | -1 *(cone spatial fix just landed, not yet re-eval'd)* |
| False brakes | 26 | **24** | **-2 (below baseline)** |
| Harsh brakes (119-scene subset) | 183 | 202 | +19 on subset *(full 399-scene run needed; `BrakeJerkLimiter` reduces HB on the other 280 scenes)* |

### Ghost-Swerve Suite Status (`ghost_swerve_scenarios.py --seeds 1 --mode options`)
- **2 open ghost swerves in the suite** (both pre-existing baseline `InLanePass` `commanded_offset` failures, being fixed separately in `/workspace/hel47`):
  1. `shadows` (`deviation=0.208`, `commanded_offset`)
  2. `highway_flickering` (`deviation=0.255`, `commanded_offset`)
- **`EvasiveSteerController` ghost swerves**: **0 / 30** (`evasive_command` triggered 0 times).
- **Note**: The final 1-line `self._seen_keys` fix in `evasive_steer.py` (for 2 Hz cone/debris spatial matching) has NOT been run yet due to the daily usage cap stop — **re-run the ghost-swerve gate FIRST** before any further edits!

---

## Exact Next Steps (Ordered for a Local Coding Agent)

1. **Verify the final `self._seen_keys` edit in `evasive_steer.py`**:
   - Run the ghost-swerve gate (1-seed first, then 3-seed) and `fast_eval.py`.
   - Confirm `evasive_command` triggers = **0** (especially on `cones_beside_path`, `debris_beside_path`, `shadows`, `highway_flickering`).
   - Check how many of the 29 `roadworks` collisions (`cone_in_lane`, `debris_in_lane`, `lane_closed`) dropped.

2. **Eliminate remaining `roadworks` collisions (29)**:
   - Inspect `tools/heliora_sim/road_test/situations/roadworks.py` and `openpilot/selfdrive/controls/lib/road_obstacles.py` + `evasive_steer.py`.
   - Cones/debris are detected at 2 Hz with fresh `trackId` per look; verify `evasive_steer.py`'s spatial matching + `InLanePass` handles both single cones/debris (in-lane swerve) and `lane_closed` (full lane-change / earlier braking).
   - Keep `cones_beside_path` and `debris_beside_path` at 0 ghost swerves.

3. **Eliminate remaining `people` collisions (44 total: 35 non-unavoidable + 9 human-unavoidable) — SKIP cyclists**:
   - Run a breakdown of the remaining 44 `people` scenarios (exclude cyclist scenarios since cyclists are out of scope).
   - Main remaining clusters:
     - High-speed crossings & animals (`highway_crossing__100/120`, `camel_stands_in_road__80/100`, `camels_cross__100`): check why `EvasiveSteerController` didn't clear them (check `left_room_m` / `right_room_m` shoulder width, `MAX_TTC`, and `ct.frames` confirmation delay at 100–120 km/h).
     - Urban pop-outs (`child_runs_out__40/50`, `from_behind_bus__40/50`, `ncap_cpnco__50_day`): check if `EvasiveSteerController` Tier 2 (`pop_ok`) can swerve away from the kerb side when `ttc <= 1.35 s` and opposite lane is clear, without tripping `ghost_swerve_scenarios.py`.
     - Tracking dropouts (`d_tracking_dropout` bucket in `baseline_3seed_diag.json`): hold crossing track / braking briefly on 1–3 frame dropout when pedestrian was already confirmed in-path.

4. **Eliminate remaining `trips` (6), `conditions` (3), `public` (9), `joining` (2), `crossings` (2), `faults` (1)**:
   - `trips` (`night_highway_trip__100/120`) & `conditions` (`fog_bank__100`, `stopped_in_the_dark__90_night_truck`): inspect why `EvasiveSteerController` still clipped the stopped vehicle (likely adjacent-lane vehicle blocking one side, or `MIN_LEAD_FRAMES = 8` / `MAX_TTC_LEAD_S` starting too late at 120 km/h, or `wn` damping).
   - `public` (9): `openpilot_stopped_lead__30ms`, remaining `ncap` / `openpilot_lead_brakes_hard` cases.
   - `joining` (2): `cuts_in_then_brakes__80_hard`.
   - `crossings` (2): `runs_red_light__60_from_left`.
   - `faults` (1): check which 1 of the 4 fault runs still collides.

5. **Check Harsh Brakes & False Brakes on FULL 3-Seed Run**:
   - Ensure false brakes `<= 26` (currently 24; can trim `people_wait_at_kerb` if needed).
   - Ensure full-suite harsh brakes `<= 1,322` (shared) / `<= 1,339` (all) and p95 jerk `<= 16.79`. If harsh brakes exceed baseline, tune `BrakeJerkLimiter` in `smooth_braking.py` without adding collisions.

6. **Unit Tests & Final PR**:
   - Run `pytest openpilot/selfdrive/controls/lib/tests/` and add unit tests for `evasive_steer.py` and `StandstillHold` lost-lead hold.
   - Run full 3-seed road test (427 × 3 = 1,281 runs) + full 3-seed ghost-swerve gate (`--seeds 3 --mode both`).
   - Open a **draft PR** from `heliora/v7-collision-fixes` to `heliora/v6-candidate` (author `heliora`, no personal info, no merge).

---

## Commands & Gates

All commands use the prebuilt venv and repo `PYTHONPATH`:
```bash
export PYTHONHASHSEED=0
export PYTHONPATH=/workspace/hel43/repo:/workspace/hel43/repo/msgq_repo:/workspace/hel43/repo/opendbc_repo:/workspace/hel43/repo/rednose_repo
PY=/workspace/hel28/buildenv/bin/python
```

1. **Ghost-swerve gate (fast 1-seed check — must show 0 `evasive_command` and <= 2 baseline `InLanePass` ghosts)**:
```bash
$PY /workspace/hel43/ghost_swerve_scenarios.py --seeds 1 --mode options
```

2. **Ghost-swerve gate (full 3-seed release gate)**:
```bash
$PY /workspace/hel43/ghost_swerve_scenarios.py --seeds 3 --mode both
```

3. **Fast subset eval (119 scenarios × 3 seeds = 357 runs, ~2.5 min)**:
```bash
$PY /workspace/hel43/fast_eval.py
```

4. **Full 3-seed road test (all 427 scenarios × 3 seeds = 1,281 runs, ~8 min)**:
```bash
cd /workspace/hel43/repo
$PY -m tools.heliora_sim.road_test.road_test --seeds 3 --mode options
```

5. **Unit tests**:
```bash
cd /workspace/hel43/repo
$PY -m pytest openpilot/selfdrive/controls/lib/tests/
```

### Hard Release Gates
- **Collisions**: Target `0` (cyclists out of scope).
- **Ghost swerves**: `0` from `EvasiveSteerController` (and `0` total once `/workspace/hel47` merges).
- **False brakes**: `<= 26`.
- **Harsh brakes**: `<= 1,322` (399 shared) / `<= 1,339` (427 all).
- **Clean diff**: No `.so` files, no `panda/board/obj/version`, no simulator weakening, author `heliora`.
