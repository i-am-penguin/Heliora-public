# HEL-49 Handover: v7 Roundabout Handling (Model + Safety Layer)

**Branch:** `heliora/v7-roundabouts` (branched from `heliora/v6-candidate` at `75f5f13c0`)  
**Worktree:** `/workspace/hel49`  
**Status:** WIP — stopped early due to daily usage cap.

## 1. Goal
Build roundabout handling for Heliora v7 (openpilot/sunnypilot-based driving stack for a 2026 Tesla Model Y HW4 on a comma four, driving in the UAE).

- **UAE roundabout rules:** right-hand traffic, counter-clockwise circulation, entering vehicles yield to circulating traffic coming from the left, often multi-lane.
- **Map independence:** do not depend heavily on OpenStreetMap. Camera/model/radar/tracks (and existing Tesla CAN signals in `opendbc` DBCs) must drive the decision; map data is a hint only.
- **Smooth braking:** use openpilot `standard` smooth braking; braking must be smooth and human-like.
- **No cyclists:** cyclists are explicitly out of scope (none where the owner drives). **Do not add any cyclist scenarios.**
- **Param gating:** put the behaviour behind a param (e.g. `HelioraRoundabout`, default on once all gates pass).

## 2. Owner Requirement: Model-Based Roundabout Handling
The owner specifically asked for a **MODEL** for roundabouts, not just rule-based logic.

Before building, complete the survey of open models and datasets that handle roundabout yielding, gap acceptance, and trajectory prediction:
- **Datasets to evaluate:** `rounD`, `INTERACTION` (includes roundabouts), `openDD` (84,774 trajectories across 7 roundabouts; paper states available for both commercial and non-commercial use at `l3pilot.eu/openDD`).
- **Motion-prediction & interaction models:** `QCNet` (`ZikangZhou/QCNet`), `HiVT` (`ZikangZhou/HiVT`), `MTR` (`sshaoshuai/MTR`), Wayformer-style models, `GameFormer` / `GameFormer-Planner` (`MCZhi/GameFormer`, `MCZhi/GameFormer-Planner`), `Trajectron++` (`StanfordASL/Trajectron-plus-plus`), `LaneGCN` (`uber-research/LaneGCN`), `m-hasan-n/roundabout`.
- **End-to-end planners:** `DiffusionDrive` (`hustvl/DiffusionDrive`), `Diffusion-Planner` (`ZhengYinan-AIR/Diffusion-Planner`), `Flow-Planner` (`DiffusionAD/Flow-Planner`), `VAD` (`hustvl/VAD`), `UniAD` (`OpenDriveLab/UniAD`), `Alpamayo` (as offline teacher).
- **openpilot / sunnypilot forks:** check existing roundabout/intersection/speed-control code and models in `sunnypilot/sunnypilot` and `sunnypilot/sunnypilot-models` so we reuse rather than reinvent.
- **For each candidate record:** license (**avoid AGPL and non-commercial**), model size/params, whether it can run natively on comma four or offline as a teacher on an RTX 3090, and required input data.
- **Pick the best option** and use it (either as a lightweight runtime gap-acceptance/yield/trajectory model on comma four, or as an RTX 3090 teacher distilled into a tiny runtime ONNX/NumPy/tinygrad model), keeping rule-based logic as a deterministic safety layer underneath.

## 3. Done So Far
- Inspected `/workspace` and existing `Heliora-public` clones without touching other active worktrees (`/workspace/hel38`, `hel43`, `hel44`, `hel45`, `hel47`).
- Started initial web survey identifying candidate datasets (`openDD`, `rounD`, `INTERACTION`) and candidate repos (`QCNet`, `HiVT`, `MTR`, `GameFormer`, `GameFormer-Planner`, `Trajectron++`, `LaneGCN`, `DiffusionDrive`, `Diffusion-Planner`, `UniAD`, `sunnypilot`, `m-hasan-n/roundabout`).
- Created `/workspace/hel49` on branch `heliora/v7-roundabouts` from `heliora/v6-candidate` (`75f5f13c0`) and wrote this handover.
- No code changes, model training, or simulator runs have been executed yet.

## 4. Exact Next Steps (For Next Agent / Local Coding Model)
1. **Finish the model & dataset survey** (verify exact SPDX licenses via GitHub web/API or repo LICENSE files, parameter counts, ONNX/exportability, comma four runtime feasibility vs RTX 3090 teacher). Write the survey table and selected architecture into `docs/roundabout_model_survey.md`.
2. **Cherry-pick harness fixes from PR 65 (`heliora/v7-fsd-scorecard`):**
   - Ensure x86 libs are on the path and use the newer x86 params library that knows `HelioraKeepRight`.
   - Note: merge suite uses `--out` (not `--json`).
   - Ensure sim messages set `alive` and `road_test` publishes `carControl`.
   - Inspect existing roundabout/scorecard scripts under `tools/heliora_sim/` on `origin/heliora/v7-fsd-scorecard` to see why the unmapped roundabout with traffic from the left failed to yield.
3. **Add the roundabout scenario suite** under `tools/heliora_sim/` (e.g. `roundabout_scenarios.py`, wired into `runner.py` / `sim_suite.sh --roundabouts`):
   - Scenarios (3 seeds each):
     1. Approach & entry deceleration
     2. Yield to circulating traffic from left (mapped)
     3. Yield to circulating traffic from left (**unmapped** roundabout, no OSM hint)
     4. Gap acceptance (tight vs safe circulating gaps)
     5. Smooth entry & merge into circulating flow
     6. Multi-lane roundabout (UAE style, inner/outer lane circulating cars)
     7. Exiting roundabout smoothly
     8. Queue behind lead vehicle at roundabout entry
     9. Pedestrians at crosswalks near roundabout entry/exit
     10. Night / low-visibility roundabout approach & yield
   - **Strictly NO cyclist scenarios.**
   - Run baseline on `heliora/v6-candidate` first and save baseline JSON metrics.
4. **Implement roundabout model + safety layer** behind param `HelioraRoundabout`:
   - Integrate the chosen gap-acceptance / yield / trajectory-prediction model (reusing existing openpilot/sunnypilot perception/track outputs and Tesla CAN signals where available).
   - Keep deterministic kinematic/TTC yield rules as a safety layer.
   - Use openpilot `standard` smooth braking profile (smooth, human-like deceleration, low jerk).
   - Add unit tests for the model inference, safety layer, and param gating.
5. **Run all verification suites and iterate until all hard gates pass.**
6. **Open a DRAFT PR** on `heliora/v7-roundabouts` against `heliora/v6-candidate` using git author name `heliora` (never any real name or personal detail). Do not merge, do not install on the car, do not run on the owner's PC without approval.

## 5. Test Commands
*(Verify exact CLI flags against `tools/heliora_sim/` after cherry-picking PR 65 harness fixes.)*

```bash
cd /workspace/hel49

# 1. Roundabout suite (3 seeds, baseline vs after)
./tools/heliora_sim/sim_suite.sh --roundabouts --seeds 3

# 2. Ghost-swerve suite (from PR 63, branch heliora/v7-ghost-swerve: tools/heliora_sim/ghost_swerve_scenarios.py)
./tools/heliora_sim/sim_suite.sh --ghost-swerve

# 3. Main road_test suite (compare vs heliora/v6-candidate baseline)
./tools/heliora_sim/sim_suite.sh --road-test --seeds 3
```

## 6. Hard Gates (All Must Pass Before Marking Ready)
- **Roundabout suite collisions:** `0` (do not excuse any collision as unavoidable).
- **Ghost swerves (PR 63 suite):** `0` (pass = `0/180`).
- **Main `road_test` regressions:** false brakes and harsh brakes must **not** increase vs `heliora/v6-candidate` baseline; numbers must go down, not up.
- **No cyclist scenarios** anywhere in the roundabout suite.
- **No AGPL or non-commercial** models/datasets in the stack.
- **Report requirements:** before/after table (roundabout collisions, failures to yield, false brakes, harsh brakes, p95 jerk, ghost swerves, main `road_test` numbers), model survey table + chosen model, what was reused, remaining gaps, and draft PR link.
