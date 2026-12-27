# Heliora FSD parity

Target: 2026 Tesla Model Y HW4, UAE, comma four. Goal is Tesla FSD (Supervised) feature coverage using only the comma harness, comma four cameras, Tesla CAN already on the harness, stock openpilot e2e outputs, and the existing Heliora UAE / lateral modules.

This branch is `feature/fsd-parity`, based on `cloud/aarch64-src`. Other branches keep their own work and are reused, not rewritten:

| Other branch | Role here |
|---|---|
| `feature/lateral-buffer` | Adjacent-vehicle lateral buffer (already merged on the base) |
| `feature/uae`, `feature/uae-perception`, `cloud/uae-signs` | UAE limits, school zones, roundabout Art. 6, sign classes STOP / GIVE_WAY |
| `cloud/tesla-can-vision` | Full DAS fusion / side detector — not duplicated; this branch only RX-decodes `DAS_road` traffic lights and stop lines |
| `cloud/side-fusion` | Side-camera fusion — not duplicated |
| `feature/longitudinal-safety` | Dedicated pedestrian / cut-in detector — not duplicated; VRU overlay here uses model `shouldStop`, leads, and sim actors |
| `feature/mount-robust` | Mount envelope — not duplicated |
| `feature/speed-bumps`, `feature/laneless` | In progress on those branches; pothole / faded-line handling here is a conservative speed cap only |
| `sim/full`, `cloud/vision-sim` | Simulation harness copied onto this branch for controls-level FSD scenarios |

Panda Tesla TX remains `0x488`, `0x2b9`, `0x27D`. Accel stays inside **-3.48 .. +2.0 m/s²**. No panda safety checks were weakened. No new hardware or cables.

Heliora is L2. The driver must supervise.

## Gap matrix

Status key: **done** = implemented on this branch or already on the base; **partial** = closest legal/safe behaviour; **other branch** = implemented elsewhere, reused; **impossible** = blocked by comma + panda + Tesla CAN TX.

| FSD capability | Status | Heliora behaviour |
|---|---|---|
| Traffic light stop-and-go | done | `DAS_road.DAS_trafficLightColor` + `DAS_stopLineDist` plus model `shouldStop`. Red/yellow stop, creep toward the line, hold. |
| Green-light chime | done | Rising green after a hold sets `HelioraFSDGreenChimeNow`; `soundd` plays the prompt chime. |
| Creeping | done | Below ~1.2 m/s, creep until the 3.5 m hold point. |
| Stop signs | done | UAE STOP class / advisory plus stop-line distance. |
| Yield / give way | done | GIVE_WAY advisory; slow and stop if the conflict stays close. |
| Automatic lane changes (speed, route, exits, merges) | partial | Auto LC with Tesla BSM (`DAS_blindSpotRear*`). Blinker TX is impossible; HUD/desire still request the change. UAE keep-right: pass on the left. |
| Blind-spot checks | done | BSM blocks LC left/right. |
| Navigate-on-route, highway interchanges, exits, city turns | done | openpilot `navd` plus offline OSM-derived UAE graph (`offline_nav.py`). Desires `turnLeft`/`turnRight`/`keep*` feed `modeld`. |
| Unprotected left/right | partial | Slow, creep, yield if a lead occupies the conflict. No dedicated cross-traffic classifier on comma cameras. |
| U-turns | partial | Nav U-turn slows to 12 km/h and requests `turnLeft`. Tight U-turn success still depends on the driving model. |
| Roundabouts, UAE left-priority | done | Existing UAE OSM + Art. 6 yield; overlay yields when left BSM/lead indicates circulating traffic. |
| Pedestrians / cyclists / scooters / animals | partial | Overlay stops on VRU flags, model `shouldStop` without a vehicle lead, and sim actors. Dedicated detector lives on `feature/longitudinal-safety`. |
| Emergency vehicles yield and pull over | partial | Advisory + right LC when the right lane is clear. No reliable siren/light classifier on the comma four; driver confirmation still required. |
| Cones and construction | partial | Cone/debris flags slow and pass around if a lane is free. Relies on model road edges / future detector. |
| Potholes and debris | partial | Debris stop; pothole 40 km/h cap. Dedicated bump detection is `feature/speed-bumps`. |
| School zones and buses | done | UAE school-zone map/signs plus school-bus stop overlay. |
| Double-parked pass-around | done | LC into the free adjacent lane, else in-lane nudge. |
| Narrow roads with oncoming traffic | done | Slow, keep right, respect road edges. |
| Speed profiles Chill / Standard / Hurry | done | Follow 1.80 / 1.45 / 1.25 s; accel max 1.2 / 1.6 / 2.0. |
| Auto max speed | done | Posted limit (never above) plus weather cap; Chill subtracts 5 km/h above 40. |
| Rain / fog / sand / night | partial | Wipers (`UI_warning.wiperSettings`), fog/sand caps, night factor. Camera weather classification is not a stock model output. |
| MRM when driver unresponsive | partial | Stock DM `noResponseForceDecel` already slows; overlay continues to a stop and nudges right. Hazard TX is impossible. |
| Driver monitoring etiquette | done | Stock DM timeouts unchanged. Overlay never weakens DM. |
| Follow distance settings | done | `HelioraFSDFollowSeconds` or profile default. |
| Hazard light response | partial | Slow for hazards-ahead flag. Cannot read vehicle-bus hazard lamps on the stock party harness. |
| HOV / express lanes | partial | UAE has limited HOV; overlay follows nav lane desire. No dedicated HOV sign TX. |
| Toll gates (Salik gantry-free) | done | OSM Salik/Darb proximity: hold lane, do not stop. |
| Lane selection for upcoming turns | done | Nav desire + auto LC into the turn lane when BSM is clear. |
| Merge / zipper | done | Slow and wait if gap < 1.6 s. |
| Start from park / drive-to-destination | impossible | See below. Closest: once the driver selects Drive and engages, nav + stop-and-go run to the destination curb. |
| Autopark | impossible | See below. Closest: RX `DAS_autoparkReady`; driver uses stock Autopark. |
| Summon / Actually Smart Summon | impossible | See below. Closest: display `DAS_summonAvailable`; no actuation. |

## Impossible through comma — exact reasons

Panda `tesla_init` TX list is only DAS_steeringControl, DAS_control, and APS_eacMonitor. `tesla_tx_hook` rejects any other address. Gear, park, summon, hazards, and blinkers are not on that list. Weakening that list is out of scope.

1. **Start from park** — `DI_gear` / park brake are RX. Closest: stay stopped until the driver selects Drive and engages openpilot.
2. **Autopark** — `DI_autoparkState` is readable; panda latches `tesla_autopark` and blocks openpilot TX. Closest: stay silent; driver uses stock Autopark.
3. **Summon** — `DAS_summonAvailable` is readable. Summon needs gear/park/body commands and Tesla phone-key auth. Closest: display availability.
4. **Actually Smart Summon** — parking-lot FSD with occupancy nets and gear control. Closest: supervised low-speed stop-and-go after the driver has already selected Drive on a mapped road.
5. **Command hazards** — `DAS_hazardLightRequest` is on `tesla_model3_vehicle.dbc`, not the party harness, and is not TX-whitelisted. Closest MRM: slow to a stop.
6. **Command blinkers** — stalk and `UI_warning` blinkers are RX-only. Closest: auto LC can steer after BSM; legal UAE indication still needs the driver stalk.
7. **Unsupervised drive-to-destination including park-in** — L2 hardware cannot take gear/park. Closest: navigate-on-route while supervised; stop when the route ends.

## Params

Master `HelioraFSD` and the per-feature flags default **ON** because the 28 FSD scenario sims passed. Speed-affecting UAE caps that pre-existed on `feature/uae` stay at their previous defaults.

| Param | Default | Meaning |
|---|---|---|
| `HelioraFSD` | 1 | Master |
| `HelioraFSDTrafficControl` | 1 | Lights, stop lines, creep, green chime |
| `HelioraFSDYield` | 1 | Stop / yield / roundabout |
| `HelioraFSDAutoLaneChange` | 1 | Auto LC with BSM |
| `HelioraFSDNav` | 1 | Nav desires + offline router; also starts `navd` |
| `HelioraFSDVRU` | 1 | Ped / cyclist / animal stop |
| `HelioraFSDConstruction` | 1 | Cones, debris, pothole cap |
| `HelioraFSDWeather` | 1 | Wiper / fog / sand / night caps |
| `HelioraFSDMRM` | 1 | Unresponsive slow-to-stop |
| `HelioraFSDSpeedProfileEnable` | 1 | Chill / Standard / Hurry |
| `HelioraFSDSpeedProfile` | 1 | 0 Chill, 1 Standard, 2 Hurry |
| `HelioraFSDFollowSeconds` | 0.0 | 0 = profile default |
| `HelioraFSDSchool` | 1 | School zone / bus |
| `HelioraFSDMerge` | 1 | Zipper |
| `HelioraFSDNarrow` | 1 | Narrow / oncoming |
| `HelioraFSDPassAround` | 1 | Double-parked |
| `HelioraFSDEmergency` | 1 | Emergency yield |
| `HelioraFSDToll` | 1 | Salik/Darb hold lane |
| `HelioraFSDHazards` | 1 | Hazard-ahead slow |

Runtime RX params written by `card`: `HelioraDASTrafficLight`, `HelioraDASStopLineM`, `HelioraWipersActive`.

Alpha longitudinal (`openpilotLongitudinalControl`) is required for the overlay to change speed. Lateral desires still apply with stock ACC.

## Navigation

`openpilot/selfdrive/heliora/offline_nav.py` routes on `data/uae_nav_graph.json` (ODbL, OSM-derived UAE waypoints: Dubai, Abu Dhabi, Sharjah, northern emirates, Al Ain, Fujairah). `navd` tries Mapbox / comma nav first and falls back to this graph when the HTTP route fails. `HelioraFSDNav` starts `navd` even if `NavigationEnabled` is off. Desires map to openpilot `Desire.turnLeft` / `turnRight` / `keepLeft` / `keepRight` / lane-change.

## Sims

Harness: `tools/heliora_sim` from `sim/full` plus `cloud/vision-sim` GPU helpers. FSD closed-loop scenarios: `tools/heliora_sim/fsd_scenarios.py` on the 100 Hz Model Y plant (`physics.py`).

Command:

```bash
PYTHONPATH=. python3 tools/heliora_sim/fsd_scenarios.py
```

Result: **28/28 PASS**

| Scenario | Feature | Result |
|---|---|---|
| red_light_stop_and_go | traffic_light | PASS |
| stop_sign | stop_sign | PASS |
| yield_sign | yield | PASS |
| roundabout_left_priority | roundabout | PASS |
| pedestrian_crossing | vru | PASS |
| cyclist | vru | PASS |
| animal_in_road | vru | PASS |
| auto_lc_slow_lead | auto_lane_change | PASS |
| auto_lc_bsm_block | auto_lane_change | PASS |
| nav_left_turn_lane | navigate | PASS |
| highway_exit_nav | navigate | PASS |
| unprotected_left | unprotected_turn | PASS |
| u_turn | u_turn | PASS |
| emergency_vehicle | emergency | PASS |
| cones_construction | construction | PASS |
| debris | construction | PASS |
| pothole | pothole | PASS |
| school_bus | school | PASS |
| double_parked | pass_around | PASS |
| narrow_oncoming | narrow | PASS |
| zipper_merge | merge | PASS |
| salik_hold_lane | toll | PASS |
| rain_wipers | weather | PASS |
| fog_sand | weather | PASS |
| mrm_unresponsive | mrm | PASS |
| hazards_ahead | hazards | PASS |
| chill_follow_gap | follow_distance | PASS |
| offline_nav_dubai_marina | navigate | PASS |

Unit tests: `pytest openpilot/selfdrive/heliora/test_fsd_parity.py` plus existing UAE tests. **107 passed** (FSD + UAE + navigation).

Controls-level `tools/heliora_sim/runner.py` on this branch: **16 PASS, 1 FAIL / 17**. The fail is `mount_tilt_extreme` (lat_dev_max 1.975 m), an out-of-envelope mount case owned by `feature/mount-robust`, not an FSD overlay regression.

Process replay (`test_processes.py --whitelist-cars TESLA`): plannerd, controlsd, lagd, and card ran with **no process errors**. Card `canValid` diffs vs upstream ref `8acf040` are expected on this fork (Heliora carstate already diverged from that ref).

## Tests still required on device

- Confirm `DAS_road` is present on the 2026 Model Y HW4 autopilot party bus in the car.
- Confirm wiperSettings polarity.
- Supervised road test of stop-and-go and nav desires.
