# Keep-right on laneless roads — handover (WIP)

Branch: `heliora/v7-keep-right`, based on `heliora/v6-candidate` (`75f5f13c0`).
This is unfinished work in progress. Do not merge. Do not install on the car. Do not touch `heliora/v6-release`. No panda or car-message changes.

## Goal

On unmarked roads, keep right at about 0.31 of the road width from the right edge (owner median: 3.38 m on a 10.2 m road, p10–p90 0.25–0.40), clamped to at least `MIN_EDGE_DISTANCE` (1.9 m) and at most one lane (3.5 m).

Parked cars on the right must keep a minimum right gap of at least the original v6 value, about +0.55 m, on all 3 seeds, with no collisions.

No scenario may regress on safety (gaps, collisions) or comfort (max sideways speed). Marked roads must stay unchanged.

Ghost-swerve suite must report ZERO ghost swerves caused by keep-right, and zero collisions. That is a hard gate.

The main road test (`tools/heliora_sim/road_test`, 3 seeds, options on) must not regress collisions, false brakes, harsh brakes or jerk against v6-candidate.

Keep the right-edge input pluggable: `KeepRight.add_scan(distances, left, right, age, v_ego, curvature)` is the scan interface a future TwinLiteNet+ (MIT) drivable-area mask can feed.

## Done so far

Only `openpilot/selfdrive/controls/lib/keep_right.py` is changed.

- `KEEP_RIGHT_TABLE` aims for 0.31 × road width, clamped to [1.9, 3.5]. `KEEP_RIGHT_SPEED_TABLE` is currently zero extra at every speed. `MIN_ROAD_WIDTH` is 5.0 m.
- Parked-car handling: `parked_step` looks for a step in the right-side profile (median of the 8 m before vs the second-closest point in the 6 m after, drop > 1.5 m), or one far point (>= 18 m) more than 1.8 m inside the edge before it. This stopped the earlier false parked detections on two-way roads.
- Remembered free edge beside the car, and a hold while the parked car is beside the car.
- Parked avoidance runs before the original undo: if a parked car is ahead and the left side has more room and room < `PARKED_CLEARANCE` (2.1 m), command left, gain 1.2, cap 0.55 m/s². It does not start the 6 s pause.
- While making room, smoothing is `PARKED_SMOOTH_TIME` 0.15 s instead of 0.5 s. This is the current tree (saved as `/workspace/hel38/base/keep_right_a7.py`).
- Faster smoothing and a higher parked accel did **not** bring the parked min gap up to +0.55 m. Raising accel to 0.75–0.90 barely changed the worst gaps and raised sideways speed to about 0.53–0.67.

Cause found: the worst parked gaps are at high speed (about 15–16 m/s). The parked car is sometimes first seen only about 13–14 m ahead, under a second before it, because far right-edge points are missing. The car has already moved to about 3.26 m from the right edge. A gentle left move cannot add the missing ~0.3 m in that time. Examples: seed 0 run 21 (gap 0.266, later right-side parked car), seed 2 run 20 (gap 0.268, later right-side parked car), seed 0 run 16 (gap 0.312, first right-side parked car, seen earlier but still short).

A speed sweep was started and had not finished when work stopped: `/workspace/hel38/sweep_speed.py`, output `/workspace/hel38/sweep_speed.json`. It tries extra distance from the right edge above 6–8 m/s. Do not treat an empty json as a result.

## Latest numbers

Keep-right sim, 40 runs × seeds 0, 1, 2. Columns: end right of center mean, end median, ends not on right (<0.64 m), mean distance to right-half center, moved max, min right gap, max sideways speed.

Original v6 (`before.json`), keep-right on:

| scenario | seed | end mean | end median | not on right | half-center | moved max | min right gap | sideways |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| two_way | 0 | 0.75 | 0.76 | 17 | 1.25 | 1.90 | 1.55 | 0.24 |
| two_way | 1 | 0.70 | 0.66 | 20 | 1.32 | 2.08 | 1.60 | 0.24 |
| two_way | 2 | 0.73 | 0.71 | 19 | 1.24 | 1.88 | 1.47 | 0.25 |
| parked_cars | 0 | 0.84 | 0.71 | 16 | 1.62 | 2.38 | 0.62 | 0.45 |
| parked_cars | 1 | 0.55 | 0.43 | 27 | 1.84 | 2.51 | 0.56 | 0.52 |
| parked_cars | 2 | 0.78 | 0.77 | 16 | 1.68 | 2.05 | 0.55 | 0.46 |
| oncoming | 0 | 0.76 | 0.80 | 17 | 1.24 | 1.90 | 1.52 | 0.24 |
| oncoming | 1 | 0.72 | 0.72 | 19 | 1.30 | 2.08 | 1.54 | 0.24 |
| oncoming | 2 | 0.74 | 0.68 | 20 | 1.24 | 1.88 | 1.49 | 0.25 |
| side_streets | 0 | 0.76 | 0.77 | 18 | 1.24 | 1.89 | 1.55 | 0.24 |
| side_streets | 1 | 0.70 | 0.65 | 20 | 1.32 | 2.08 | 1.60 | 0.24 |
| side_streets | 2 | 0.74 | 0.72 | 18 | 1.24 | 1.99 | 1.49 | 0.25 |

one_way_lane, open_area, junction, marked: unchanged in the current version, except one_way seed 1 moved_max 0.12 / sideways 0.08 before vs 0.00 / 0.00 now.

Current version, full eval `after7.json` (faster parked smoothing):

| scenario | seed | end mean | end median | not on right | half-center | moved max | min right gap | sideways |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| two_way | 0 | 1.16 | 1.17 | 2 | 0.84 | 1.96 | 1.07 | 0.25 |
| two_way | 1 | 1.18 | 1.21 | 3 | 0.84 | 2.16 | 1.02 | 0.25 |
| two_way | 2 | 1.17 | 1.19 | 2 | 0.80 | 2.07 | 1.24 | 0.25 |
| parked_cars | 0 | 0.77 | 0.67 | 20 | 1.69 | 2.35 | 0.27 | 0.51 |
| parked_cars | 1 | 0.40 | 0.33 | 31 | 1.99 | 2.45 | 0.43 | 0.49 |
| parked_cars | 2 | 0.70 | 0.61 | 24 | 1.76 | 2.17 | 0.27 | 0.51 |
| oncoming | 0 | 1.17 | 1.17 | 2 | 0.82 | 1.98 | 1.07 | 0.25 |
| oncoming | 1 | 1.19 | 1.24 | 3 | 0.82 | 2.17 | 1.01 | 0.25 |
| oncoming | 2 | 1.17 | 1.21 | 2 | 0.80 | 2.16 | 1.22 | 0.25 |
| side_streets | 0 | 1.16 | 1.15 | 2 | 0.84 | 1.93 | 1.07 | 0.25 |
| side_streets | 1 | 1.17 | 1.21 | 3 | 0.85 | 2.16 | 0.95 | 0.25 |
| side_streets | 2 | 1.16 | 1.18 | 2 | 0.82 | 2.10 | 1.23 | 0.25 |

Parked min gap is 0.27 / 0.43 / 0.27 m. Required: at least 0.62 / 0.56 / 0.55 m. Not met. No parked collisions (gaps positive). Parked sideways 0.51 / 0.49 / 0.51 vs original 0.45 / 0.52 / 0.46: seed 0 and seed 2 are slightly worse.

Achieved end distance to the right edge / road width, current code (`ratio.txt`):

- two_way median 0.351 (p10 0.328, p90 0.382), mean width 8.0
- oncoming median 0.349 (p10 0.325, p90 0.382)
- side_streets median 0.350 (p10 0.328, p90 0.385)

Original v6 (`ratio_orig.txt`): two_way median 0.412, oncoming 0.412, side_streets 0.415.

Owner target median 0.31, range 0.25–0.40. Current 0.35 is inside that range and closer than original 0.41, but about 0.04 width further from the edge than 0.31. By speed, two_way median ratio is 0.356 (5–8 m/s), 0.353 (8–11), 0.348 (11–14), 0.344 (14–16).

Not run yet: ghost-swerve suite, road test, unit tests, draft PR.

## Next steps

1. If `/workspace/hel38/sweep_speed.json` is non-empty, read it. Otherwise rerun:
   `cd /workspace/hel38/repo && PYTHONPATH=$PWD:$PWD/msgq_repo /workspace/hel28/buildenv/bin/python ../sweep_speed.py > ../sweep_speed.json 2> ../sweep_speed.err`
   Prefer a speed standoff that lifts parked min gap to >= 0.55 on every seed without pushing the two_way median ratio above about 0.40, and without sideways speed above the original parked values (0.45 / 0.52 / 0.46) or two_way 0.25.
2. If a global speed standoff spoils the 0.31 ratio, keep the 0.31 target on a clear road, and after a right-side parked car has been seen, do not return all the way to the edge at high speed. The first right-side parked car can still be the worst one (seed 0 run 16), so also keep more room at high speed until the far right edge has been seen clear. Do not raise `MAX_PARKED_LAT_ACCEL` as the main fix: 0.75 and 0.90 left worst gaps near 0.26–0.28 and hurt comfort.
3. To pass a parked car without moving left, distance from the car center to the right edge needs to be about 3.54 m (half car 0.99 + gap 0.55 + parked depth 2.0). At high speed the current car sits near 3.26 m and does not move left in time.
4. Re-run the 3-seed keep-right eval and the ratio check. Checkpoint outputs to files.
5. Copy `tools/heliora_sim/ghost_swerve_scenarios.py` from `origin/heliora/v7-ghost-swerve` into this repo (do not commit that suite unless asked). Run it. Gate: zero ghost swerves and zero collisions.
6. Run the road test, 3 seeds, options on, and compare with v6-candidate.
7. Add unit tests. Existing tests that may fail: `openpilot/selfdrive/controls/tests/test_keep_right.py` `test_stays_where_people_drive` (right distances 2.2/2.6/2.9 on widths 6/7/8; new targets are 1.90/2.17/2.48), and `tools/heliora_sim/test_keep_right.py` which requires `min_right_gap > 0.4`.
8. Note in the PR that `add_scan` is the plug point for a TwinLiteNet+ drivable-area mask.
9. Commit as heliora `<heliora@users.noreply.github.com>`. Push `heliora/v7-keep-right`. Open a **draft** PR into `heliora/v6-candidate` with the results table. Do not merge.

## Test commands

```bash
cd /workspace/hel38/repo
export PYTHONPATH=$PWD:$PWD/msgq_repo
PY=/workspace/hel28/buildenv/bin/python

# 3-seed keep-right scenarios, writes JSON at the end
$PY ../eval_kr.py > ../after_next.json 2> ../after_next.err

# parked + two_way only, faster
$PY ../eval_parked.py parked_cars,two_way > ../parked_next.json

# achieved ratio
$PY ../ratio.py

# unit tests
$PY -m pytest openpilot/selfdrive/controls/tests/test_keep_right.py tools/heliora_sim/test_keep_right.py -q

# ghost swerve, after copying the suite from origin/heliora/v7-ghost-swerve
git fetch origin heliora/v7-ghost-swerve
git show FETCH_HEAD:tools/heliora_sim/ghost_swerve_scenarios.py > tools/heliora_sim/ghost_swerve_scenarios.py
$PY tools/heliora_sim/ghost_swerve_scenarios.py --seeds 3 --mode both --workers 2 --json ../ghost.json

# road test
$PY tools/heliora_sim/road_test/run.py --mode options --workers 2 --out ../road_options.json
```

## Gates

- Keep-right end position about 0.31 of road width from the right edge, inside the owner's 0.25–0.40 band.
- parked_cars min right gap >= original v6 on each seed: 0.62, 0.56, 0.55 m. No collisions.
- No scenario worse than original v6 on min right gap, collisions, or max sideways speed.
- Marked roads unchanged.
- Ghost-swerve suite: exactly zero ghost swerves, zero collisions.
- Road test, 3 seeds, options on: collisions, false brakes, harsh brakes and jerk no worse than v6-candidate.
- Draft PR only. No merge, no car install.
