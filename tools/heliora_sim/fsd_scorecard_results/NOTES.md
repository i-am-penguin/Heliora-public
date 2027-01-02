# Scorecard notes

Simulation only, on heliora/v6-candidate 75f5f13c0. Nothing was installed on the car.

## Simulators

| Simulator | Ran here? | What it showed |
|---|---|---|
| tools/heliora_sim suites | Yes | Closed-loop controls with the car's planner. Camera and detector are modelled, not rendered. |
| MetaDrive 0.5.0 (Apache-2.0) | Yes, headless CPU, Mesa llvmpipe | Rendered RGB frames at about 1.2-2.0 FPS, 128x72, 5 road types x 3 seeds, 15/15 stayed on the road. The driver was a simple lane follower, **not Heliora**. Too slow on this CPU to run openpilot modeld closed loop. |
| Argoverse 2 motion val | Yes, 12 public scenes, 45 runs | No sign-up. Heliora 43/45 pass, 2 collisions, 0 harsh brakes. Stock comparison in the same runner: 43/45 pass, 2 collisions, 33 harsh brakes. |
| CARLA 0.9.15 (MIT) | No | Needs a GPU. Package and instructions: scripts/windows/carla_3090/. Not run on the PC. |
| Waymax / nuPlan | No | nuPlan needs a large download and the local data root was empty. Waymax is not a simple public wheel here. Not used. |

## Harness fixes

The stop-sign, speed-bump and braking suites finished, but their stderr was full of caught exceptions: the planner was given a plain dict, so FSDRuntime could not read `sm.alive`, and road_test did not publish `carControl`, so the green-light check raised. The message objects now look like SubMaster. Reruns matched the previous results exactly (stop signs, bumps, crossing traffic, braking, merge, shipped road test 93/4/357, options 46/9/428).

The first launch failures were missing x86 libraries: the checkout ships aarch64 `libparams_c.so`, and acados needs `LD_LIBRARY_PATH`. Merge uses `--out`, not `--json`.

The ghost-swerve suite from PR 63 failed to start until `libparams_c.so` knew `HelioraKeepRight`. After that it ran: **11 ghost swerves in 180 runs**, all with options on, matching the PR 63 baseline. Exit code 1 means the zero-swerve gate failed.

## Biggest gaps, ranked by how much they stop this feeling like FSD

1. **Pedestrians and cyclists.** Shipped people family: 43/58 collisions. Turn the detector on only with a false-brake check: options mode still had 17/58. Candidate: RF-DETR Nano, trained with night frames.
2. **Roadworks, debris, blocked laneless roads, and no evasive steer.** Debris in lane 6/6 collisions, lane closed 4/4, blocked laneless road 14/40. Braking alone cannot clear a blocked lane. Evasive avoidance is missing.
3. **Laneless keep-right.** On unmarked two-way roads, 10/25 runs still end over the middle. TwinLiteNet+ can supply the right road edge.
4. **Speed bumps.** Off by default. Unmarked bumps are crossed at 40-60 km/h. Even with detections fed in, shadows cause false slowing. Needs a camera model with zero false alarms, gated to 40 km/h and below, never on highways.
5. **Roundabouts, give-way, U-turns, camera-only lights.** Unmapped roundabouts and give-way signs are mostly not seen. U-turns are not executed. Red lights stop only when Tesla DAS_road reports them.

Ghost swerves are a separate hard gate: 11/180, from lateral nudges on false debris, shadows and flickering detections when options are on. Shipped mode had 0/90 in the PR 63 baseline.
