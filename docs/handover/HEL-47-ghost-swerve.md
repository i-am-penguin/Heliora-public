# HEL-47 ghost-swerve fix — WIP handover

Stopped because the daily usage cap was reached. This branch is WIP. Do not merge. Do not install anything on the car.

## Goal

Fix the driving code so the ghost-swerve suite passes with **zero ghost swerves in both modes**, without adding collisions or false brakes anywhere else. v7 ships only with zero collisions and zero ghost swerves.

Branch: `heliora/v7-no-ghost-swerve`, based on `heliora/v7-ghost-swerve` (the ghost-swerve suite, draft PR 63).
Worktree: `/workspace/hel47`.

## Done so far

Two driving-code changes, plus one unit-test update:

1. `openpilot/selfdrive/controls/lib/road_obstacles.py`
   - A cone or debris is offered to `InLanePass` only after a continuous streak of **4 looks lasting at least 0.80 s** (`PASS_LOOKS`, `PASS_SPAN_S`). The span is measured from the first look of the streak to the last look, so a track that disappears does not keep ageing into confirmation. A gap longer than 1.25 s starts the streak again.
   - The object must be in or intruding on the path. Clearance is `abs(y) - half_width - 0.96`. Cones need clearance < 0.18 m. Debris needs clearance < 0.02 m, because the detector often places debris closer to the centre than it is.
   - Braking for an unconfirmed or beside-path object is unchanged.
   - `to_pass()` now considers `found`, not only `sure`, and then applies the stricter pass check.

2. `openpilot/selfdrive/modeld/lateral_offset.py`
   - Ignore the left blind-spot flag (and left threat scale) when the left lane line is not confident **and** the car is on the right of a two-way road: both road edges are confident and the left edge is more than 1.0 m farther than the right edge.
   - This stops the 0.30 m buffer shift caused by an oncoming car alongside on an unmarked road. It does not ignore a left blind spot on a marked road, or when the road edges are symmetric.

3. `openpilot/selfdrive/controls/lib/tests/test_road_obstacles.py`
   - The passing test now uses a cone at -1.1 m for 2.0 s, because a cone at -1.8 m is beside the path and is no longer offered.

## Verified result (PASS_LOOKS = 4)

Ghost-swerve suite, 3 seeds, both modes, 180 runs: **0 ghost swerves, PASS, exit 0**.
Report: `/workspace/hel47-results/ghost_after4.json`.

| Scenario | Shipped ghost | Shipped max dev (m) | Options ghost | Options max dev (m) | Options near misses |
|---|---:|---:|---:|---:|---:|
| clean_straight_marked | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| clean_curve_marked | 0/3 | 0.019 | 0/3 | 0.019 | 0 |
| clean_straight_unmarked | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| clean_curve_unmarked | 0/3 | 0.002 | 0/3 | 0.002 | 0 |
| phantom_1_frame_marked | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| phantom_2_frames_unmarked | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| phantom_3_frames_marked_curve | 0/3 | 0.002 | 0/3 | 0.014 | 0 |
| phantom_4_frames_unmarked_curve | 0/3 | 0.005 | 0/3 | 0.016 | 0 |
| phantom_5_frames_marked | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| phantom_detector_1_frame | 0/3 | 0.000 | 0/3 | 0.003 | 0 |
| phantom_detector_3_frames | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| phantom_detector_5_frames | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| flickering_marked | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| flickering_unmarked | 0/3 | 0.055 | 0/3 | 0.033 | 0 |
| shadows | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| overpass | 0/3 | 0.000 | 0/3 | 0.025 | 0 |
| shadows_unmarked_road_edges | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| parked_cars_marked | 0/3 | 0.000 | 0/3 | 0.250 | 3 |
| parked_cars_unmarked | 0/3 | 0.000 | 0/3 | 0.286 | 3 |
| pedestrians_kerb_marked | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| pedestrians_kerb_unmarked | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| oncoming_marked | 0/3 | 0.000 | 0/3 | 0.250 | 3 |
| oncoming_unmarked | 0/3 | 0.000 | 0/3 | 0.017 | 0 |
| cones_beside_path | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| debris_beside_path | 0/3 | 0.000 | 0/3 | 0.011 | 0 |
| lead_brakes_urban | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| lead_brakes_highway | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| highway_false_positives | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| highway_flickering | 0/3 | 0.000 | 0/3 | 0.000 | 0 |
| highway_false_side_warning | 0/3 | 0.000 | 0/3 | 0.297 | 3 |

Baseline before the fix was 11/180 ghost swerves, all in options mode.

Near misses that remain are the 0.30 m blind-spot buffer for parked cars, marked oncoming traffic, and the scripted highway side warning. They stay under the 0.30 m deviation limit, so they are not ghost swerves.

Unit tests after this code: 64 passed (`test_road_obstacles`, `test_in_lane_pass`, `test_lateral_offset`, `test_ghost_swerve_scenarios`).

## Road test and roadworks

Main road test, fast-eval style, options mode, 119 scenarios × 3 seeds = 357 runs.
This was run **before** the stale-look window was relaxed from 0.30 s to `PASS_GAP_S` (1.25 s). Ghost suite and roadworks were rerun after that relaxation; the main road test was not.

| | Collisions | False brakes | Harsh brakes |
|---|---:|---:|---:|
| Baseline shared subset (100 scenarios, no roadworks, 300 runs) | 106 | 26 | 183 |
| After fix, same subset | 106 | 26 | 183 |
| Baseline all 119 × 3 | 136 | 26 | 184 |
| After fix, all 119 × 3 | 136 | 26 | 184 |

No new collisions and no new false brakes on that run.

Full roadworks family, options mode, 28 scenarios × 3 seeds = 84 runs, after the relaxation (`/workspace/hel47-results/roadworks_after4.json`):

| | Collisions | False brakes | Harsh brakes | Stuck |
|---|---:|---:|---:|---:|
| Baseline | 30 | 0 | 17 | 1 |
| After fix | 30 | 0 | 19 | 1 |

The extra 2 harsh brakes are `cone_in_lane__50_edge` seed 1 (0 → 2). Collisions did not increase. The edge cone is still nudged: max shift 0.475 → 0.445. `debris_at_edge__40_right` still nudges (0.432 → 0.388).

With obstacle passing disabled entirely, roadworks collisions stayed the same as the baseline. Centre-lane debris and cones are hit because there is no room to pass inside the lane, not because the nudge is missing. Edge obstacles do not collide even without a nudge.

## Unfinished experiment

`PASS_LOOKS` was changed from 4 to 3 to see whether confirming one cone look earlier removes the 2 extra harsh brakes. The ghost-swerve rerun for that change was interrupted at 60/180 and has no result. **The committed code is back at PASS_LOOKS = 4**, which is the version that scored 0/180.

## Next steps

1. Do not start from PASS_LOOKS = 3 unless you rerun the full ghost suite.
2. Rerun the main road test on the committed code, because the saved fast-eval result predates the stale-look relaxation.
3. Try to remove the 2 extra harsh brakes on `cone_in_lane__50_edge` seed 1 without bringing ghost swerves back. Cone looks are about 0.5 s apart, so 4 looks means confirmation at about 1.5 s. A smaller change is safer than dropping to 3 looks if 3 looks lets a shadow through.
4. Confirm that a confirmed cone or debris that is actually in the path is still offered to `InLanePass`.
5. Open a draft PR from `heliora/v7-no-ghost-swerve` into `heliora/v7-ghost-swerve` only after those checks. Do not merge. Do not install on the car.
6. Commit as author `heliora <heliora@users.noreply.github.com>`. Do not commit the locally rebuilt `.so` files or `panda/board/obj/version`.

## Commands

```bash
cd /workspace/hel47
export PYTHONPATH=/workspace/hel47:/workspace/hel47/msgq_repo:/workspace/hel47/opendbc_repo:/workspace/hel47/rednose_repo
PY=/workspace/hel28/buildenv/bin/python

$PY tools/heliora_sim/ghost_swerve_scenarios.py --seeds 3 --mode both --json /workspace/hel47-results/ghost_next.json
# gate: exit 0 and "Ghost swerves: 0 in 180 runs"

$PY /workspace/hel47-results/road_eval.py /workspace/hel47 /workspace/hel47-results/fast_next.json options
# gate: shared subset collisions 106, false brakes 26, harsh brakes 183, and no increase

$PY /workspace/hel47-results/road_eval.py /workspace/hel47 /workspace/hel47-results/roadworks_next.json options roadworks
# gate: collisions 30, false brakes 0; harsh brakes should not stay above 17 if it can be fixed without ghost swerves

$PY -m pytest -q openpilot/selfdrive/controls/lib/tests/test_road_obstacles.py openpilot/selfdrive/modeld/tests/test_in_lane_pass.py openpilot/selfdrive/modeld/tests/test_lateral_offset.py tools/heliora_sim/test_ghost_swerve_scenarios.py
```

## Gates

- Ghost swerves: exactly 0/180, both modes.
- Main road test: no added collisions or false brakes versus 106 collisions, 26 false brakes, 183 harsh brakes on the shared subset.
- Roadworks: collisions stay 30, false brakes stay 0, and in-path cone/debris nudges still happen.
- Draft PR only. No merge. No car install.
