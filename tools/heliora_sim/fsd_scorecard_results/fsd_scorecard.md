# Heliora FSD feature scorecard

Base: heliora/v6-candidate 75f5f13c0. Simulation only. Not a car test.

## Hard gates

- Zero collisions: **FAIL**. Any collision fails. Shipped road test 93, options road test 46 (same 427 scenes, different settings), crossing traffic 13, braking 38, merge 0. Also outside this sum: blocked laneless road 14/40 crashes, narrow oncoming 3/40, in-lane pass 4/40, 15/40 and 9/40, Argoverse 2 replay 2/45.
- Zero ghost swerves: **FAIL** (11 ghost swerves in 180 runs).

## Features

| Feature | Verdict | Runs | Collisions | False brakes | Harsh brakes | Evidence |
|---|---|---:|---:|---:|---:|---|
| Lane keeping | partial | 400 | 0 | 0 | 0 | Lane-keeping suite: curves stayed in lane; faded lines and crests departed often (faded_nothing 26/40, faded_lead 25/40, crest_curve 12/40). |
| Laneless driving / keep right | partial | 200 | 17 | 0 | 0 | Keep-right still ends over the middle in 10/25 runs on two-way, parked-car, oncoming and side-street unmarked roads. Blocked laneless road: 14/40 crashes. Narrow oncoming: 3/40 crashes. |
| Lane changes (auto and nav) | partial | 79 | 0 | 0 | 0 | Nav lane suite: 79/79 scenarios passed and 0/2000 random drives violated the indicator rule. The driver must still use the stalk; panda cannot command blinkers. In-lane pass beside traffic collided 4/40, 15/40 and 9/40. |
| Merges | partial | 60 | 0 | 0 | 23 | Merge suite, shipped detector setting: 12/60 runs had a problem (ran out of lane, harsh brake, or cut someone off). Collisions 0. |
| Highway interchanges / exits | partial | 79 | 0 | 0 | 0 | Nav suite passed exit and fork cases when the indicator is used. Late-exit protection is a warning, not an automatic exit. |
| Traffic lights | partial | 60 | 2 | 0 | 4 | With Tesla DAS_road light and stop line, red and yellow stops passed (6/9 gap runs, including 3 camera-only runs that did not stop). Traffic-control suite 47/47 with 0 red-light runs. Road test runs_red_light (another vehicle crossing on red): 2/4 collisions. Camera-only red light is not wired to the brakes. |
| Stop signs | partial | 42 | 0 | 0 | 0 | Stop-sign suite with sign input enabled: 29/42 stop-sign runs stopped before the sign. Misses include night 40 km/h, day 50 km/h and a small sign. HelioraStopSigns is on by default, but only with openpilot longitudinal control. |
| Give way | partial | 6 | 0 | 0 | 0 | Give-way runs slowed in 4/6 cases and did not stop. The sign detector misses most give-way signs, so this depends on the map. |
| Roundabouts | partial | 15 | 0 | 0 | 0 | Mapped roundabout yield slowed (3/6 gap runs passed, the unmapped circulating-left cases did not). Road-test roundabout scenes: 0/9 collisions. Unmapped roundabouts have no vision detector. |
| Unprotected left turns | partial | 18 | 1 | 0 | 0 | Crossing-traffic left turns against oncoming traffic: 1 collision in 18 runs, and the car usually stopped. Side-road traffic from the left or right still collided (5 of 6 runs at 40 km/h). Not FSD-like gap selection through a junction. |
| U-turns | missing | 6 | 0 | 0 | 0 | U-turn checks passed 0/6. The approach did not slow from 40 km/h, and openpilot has no 180-degree U-turn path. u_turn_ahead in the road test is another car turning across us, not the ego doing a U-turn. |
| Yielding to pedestrians and cyclists | partial | 58 | 43 | 0 | 25 | Shipped road test people family: 43/58 collisions. Options mode: 17/58 collisions, with false brakes for people waiting at the kerb. Most shipped collisions are not_detected because the object detector is off by default. |
| Emergency vehicles | partial | 6 | 0 | 0 | 0 | Siren slowdown passed 3/6 gap runs, but the car slowed to about 15 km/h with harsh braking. Pull-over and silent flashing lights are missing. No rear camera. |
| Speed limit adaptation | pass | 6 | 0 | 0 | 0 | Posted-limit drop 120 to 80 and school zone 30 passed 6/6, with no harsh brakes. This uses the limit input, not a camera reading of the sign. |
| Speed bumps | missing | 55 | 0 | 12 | 0 | HelioraSpeedBumps is off by default. Road test unmarked bumps: bump_too_fast in 4 scenes, crossing at 40-60 km/h. With bump detections fed to the controller, 41/51 bump runs slowed by at least 8 km/h, and 12/27 false-bump runs slowed anyway (shadows). |
| Roadworks, obstacles and debris | partial | 21 | 12 | 0 | 0 | Shipped road test roadworks/debris/cone scenes: 12/21 collisions. Debris in lane 6/6, lane closed 4/4. |
| Cut-ins | partial | 27 | 1 | 0 | 27 | Shipped cut-in scenes: 1/27 collisions, 27 harsh brakes. Avoids the hit, often by braking hard or tailgating. |
| Slow trucks | partial | 14 | 0 | 0 | 34 | Slow vehicle and slow truck scenes: 0/14 collisions, 34 harsh brakes. |
| Smooth stop-and-go | partial | 165 | 38 | 0 | 138 | Queue scenes had no collisions. Braking suite: 38 collisions and 138 harsh brakes in 150 runs, mostly congestion, panic lead and unavoidable stops. |
| Navigation following | partial | 53 | 0 | 0 | 0 | FSD scenario suite 53/53 includes map, offline nav and exit lane changes, but those checks are planner-level and still require the indicator. |
| Natural behaviour (creep, gap choice, comfort) | partial | 6 | 0 | 4 | 357 | Creep to the stop line and gap choice passed 6/6 in the overlay sim. Shipped road test comfort is not human-like overall: 357 harsh brakes and 4 false brakes in 427 scenes. Simulated human: fewer collisions, still many harsh brakes. |
| Evasive avoidance (steer around when it cannot stop) | missing | 0 | 0 | 0 | 0 | No evasive steering planner exists. Blocked-road and debris-in-lane collisions are handled only by braking, and braking is not always enough. Ghost-swerve rules also forbid lateral moves when nothing requires evasion. |
