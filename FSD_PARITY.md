# Heliora FSD parity

Target: 2026 Tesla Model Y HW4, UAE, comma four. Goal is Tesla FSD (Supervised) feature coverage using only the comma harness, comma four cameras, Tesla CAN already on the harness, stock openpilot e2e outputs, and the existing Heliora UAE / lateral modules.

This branch is `feature/fsd-parity`, based on `cloud/aarch64-src`. Other branches keep their own work and are reused, not rewritten:

| Other branch | Role here |
|---|---|
| `feature/lateral-buffer` | Adjacent-vehicle lateral buffer (already merged on the base) |
| `feature/uae`, `feature/uae-perception`, `cloud/uae-signs` | UAE limits, school zones, roundabout Art. 6, sign classes STOP / GIVE_WAY |
| `cloud/tesla-can-vision` | Full DAS fusion / side detector — not duplicated; this branch RX-decodes DAS lights, stop lines, side/cross-traffic, FCW |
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
| Green-light chime | done | Tesla's light turning green, or the driving model wanting to go while the driver waits first in line, sets `HelioraFSDGreenChimeNow`; `soundd` plays the prompt chime. |
| Creeping | done | Below ~1.2 m/s, creep until the 3.5 m hold point. |
| Stop signs | done | The object detector finds the sign, `heliora/stop_signs.py` stops the car and holds it until the driver taps the accelerator (`HelioraStopSigns`, only with openpilot longitudinal control). Needs the detector model compiled on the comma. |
| Yield / give way | done | GIVE_WAY advisory; slow and stop if the conflict stays close. |
| Automatic lane changes (speed, route, exits, merges) | partial | Heliora proposes the change, HUD + chime announce it, and steering starts only after the driver indicator / stalk is on. BSM still blocks. UAE keep-right: pass on the left. |
| Blind-spot checks | done | BSM blocks LC left/right. |
| Navigate-on-route, highway interchanges, exits, city turns | done | Tesla screen nav when `0x238` is seen, else Mapbox / comma nav, else the offline UAE OSM graph. Map fusion can also pick a lane. Indicator still required before LC. |
| Unprotected left/right | partial | Creep and yield using DAS cross-traffic (`DAS_longCollisionWarning`), side collision, side-camera threat, and leads. |
| U-turns | partial | Nav U-turn slows to 12 km/h and requests `turnLeft`. Tight U-turn success still depends on the driving model. |
| Roundabouts, UAE left-priority | done | Existing UAE OSM + Art. 6 yield; overlay yields when left BSM/lead indicates circulating traffic. |
| Pedestrians / cyclists / scooters / animals | partial | Overlay stops on VRU flags, model `shouldStop` without a vehicle lead, and sim actors. Dedicated detector lives on `feature/longitudinal-safety`. |
| Emergency vehicles yield and pull over | partial | DAS side collision plus a fast-closing second lead proposes a right pull-over. Indicator required. No siren classifier. |
| Cones and construction | partial | Cone/debris flags slow and pass around if a lane is free. Relies on model road edges / future detector. |
| Potholes and debris | partial | Debris stop; pothole 40 km/h cap. Map incidents can also slow. Dedicated bump detection is `feature/speed-bumps`. |
| School zones and buses | done | UAE school-zone map/signs plus school-bus stop overlay. |
| Double-parked pass-around | done | LC into the free adjacent lane after the indicator, else in-lane nudge. |
| Narrow roads with oncoming traffic | done | Slow, keep right, respect road edges. |
| Speed profiles Chill / Standard / Hurry | done | Follow 1.80 / 1.45 / 1.25 s; accel max 1.2 / 1.6 / 2.0. |
| Auto max speed | done | Posted / fused map limit (never above) plus weather cap; Chill subtracts 5 km/h above 40. |
| Rain / fog / sand / night | partial | Wipers (`UI_warning.wiperSettings`), fog/sand caps, night factor. Camera weather classification is not a stock model output. |
| MRM when driver unresponsive | partial | Stock DM `noResponseForceDecel` already slows; overlay continues to a stop and nudges right. Hazard TX is impossible. |
| Driver monitoring etiquette | done | Stock DM timeouts unchanged. Overlay never weakens DM. |
| Follow distance settings | done | `HelioraFSDFollowSeconds` or profile default. |
| Hazard light response | partial | Slow for hazards-ahead flag. Cannot read vehicle-bus hazard lamps on the stock party harness. |
| HOV / express lanes | partial | UAE has limited HOV; overlay follows nav lane desire. No dedicated HOV sign TX. |
| Toll gates (Salik gantry-free) | done | OSM Salik/Darb proximity: hold lane, do not stop. |
| Lane selection for upcoming turns | done | Nav / fusion desire + proposed LC into the turn lane when BSM is clear; indicator required. |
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
6. **Command blinkers** — stalk and `UI_warning` blinkers are RX-only. Heliora announces the lane change; the driver taps the stalk.
7. **Unsupervised drive-to-destination including park-in** — L2 hardware cannot take gear/park. Closest: navigate-on-route while supervised; stop when the route ends.

## Lane-change indicator rule

UAE law requires indicating before any lane change. Heliora cannot TX blinkers. Auto LC, nav/exit LC, and incident pass-around therefore:

1. Decide and announce (`HelioraFSDAdvisory` + `HelioraFSDLaneChangeChimeNow`).
2. Execute only when `carState` blinker or `SCCM_leftStalk` shows the matching indicator.

Sim `auto_lc_blinker_off` fails the run if any scenario steers a lane change with the indicator off.

### DAS turn-indicator / lane-change search

Searched `tesla_can.dbc`, `tesla_model3_party.dbc`, `tesla_model3_vehicle.dbc`, and panda `tesla.h`:

| Signal | ID | Bus in public DBC | Harness | Can Heliora command it? |
|---|---|---|---|---|
| `DAS_autoLaneChangeState` | `0x39B` / party `0x39B` | Autopilot / party RX | Visible as DAS status | RX only. Reports ALC state; it is not a request Heliora can send. |
| `DAS_turnIndicatorRequest` + `Reason` | `0x3E9` (1001) `DAS_bodyControls` | `tesla_model3_vehicle.dbc` transmitter `VEH`; `tesla_can.dbc` sender `XXX` | Stock comma Tesla harness taps party (bus 0) and autopilot-party (bus 2). Vehicle CAN needs the A-pillar tap. | No. Panda TX whitelist is only `0x488`, `0x2b9`, `0x27D`. Forwarding or modifying `0x3E9` would require weakening safety, which this branch does not do. |
| `DAS_hazardLightRequest` | `0x3E9` | Vehicle | Same as above | No. |

Stock Tesla DAS will auto-lane-change when Autopilot / FSD is engaged and the driver (or DAS) has requested it. With comma intercepting the autopilot bus, Heliora is the lateral controller. The car body still needs a blinker request on the vehicle/body path. Heliora therefore waits for the stalk.

## Tesla screen navigation (CAN)

Public Model 3/Y maps:

| Message | ID | Public bus | comma Tesla harness on 2026 Model Y HW4 |
|---|---|---|---|
| `UI_driverAssistMapData` (`UI_nextBranchDist`, `UI_nextBranchLeftOffRamp` / `RightOffRamp`, `UI_roadClass`, `UI_mapSpeedLimit`, `UI_controlledAccess`, `UI_navRouteActive`) | `0x238` (568) | Chassis CAN, gateway `GTW` (`tesla_can.dbc`) | Stock OBD-C harness sees party bus 0 and autopilot-party bus 2. Chassis / vehicle usually need the X179 / X177 tap. Reader accepts `0x238` on any bus panda delivers. |
| `UI_gpsVehicleSpeed` | `0x2F8` (760) in `tesla_can.dbc` | GTW | Same chassis/gateway caveat. |
| `UI_gpsVehicleSpeed` as `0x3D9` (985) | cited in some community lists | Not in opendbc Model 3 party DBC | Treat as unconfirmed on this harness. |
| `DAS_autopilotState` ACTIVE_NAV | `DAS_status` `0x39B` | Party / AP party | Visible. Used as a nav-active hint. |
| Destination / ETA / next-turn text | — | Not present on public party DBCs | Not available. Offline graph / Mapbox / fusion fill maneuvers. |

Owner route `<dongle-id>/00000000--7a747f0735` was not reachable as a public rlog from this environment. `HelioraTeslaNav` therefore defaults **OFF** until an on-device check confirms `0x238`. When the flag is on and a frame is seen, Tesla nav wins over Mapbox and the offline graph.

`tesla_nav.py` publishes next-branch distance/side, road class, map speed, and nav-active. Missing frames fall back cleanly.

## Tesla screen route via Fleet API (no Chassis tap)

`0x238` is Chassis CAN and is out of the stock harness. Heliora therefore reads the same screen route from Tesla's official Fleet API / Fleet Telemetry. No new cables.

Verified against [Tesla Fleet Telemetry available data](https://developer.tesla.com/docs/fleet-api/fleet-telemetry/available-data), [vehicle endpoints](https://developer.tesla.com/docs/fleet-api/endpoints/vehicle-endpoints), and `teslamotors/fleet-telemetry` `vehicle_data.proto`:

| Field | Where | vehicle_data equivalent | Notes |
|---|---|---|---|
| `active_route_destination` | `GET /api/1/vehicles/{vin}/vehicle_data` `drive_state` | `DestinationName` | Invalid / empty if no destination |
| `active_route_latitude` / `active_route_longitude` | `drive_state` | `DestinationLocation` | Needs `vehicle_location` scope; request `endpoints=drive_state;location_data` |
| `active_route_minutes_to_arrival` | `drive_state` | `MinutesToArrival` | Firmware 2024.26+ for telemetry |
| `active_route_miles_to_arrival` | `drive_state` | `MilesToArrival` | Firmware 2024.26+ for telemetry |
| `active_route_traffic_minutes_delay` | `drive_state` | `RouteTrafficMinutesDelay` | |
| `active_route_energy_at_arrival` | `drive_state` | `ExpectedEnergyPercentAtTripArrival` | Logged only |
| `RouteLine` | Fleet Telemetry only | none | Base64 of a precision-6 Google polyline. Not in `vehicle_data`. |
| `RouteLastUpdated` | Fleet Telemetry | none | Tesla documents this field as broken; it returns no data |
| `DestinationName` | Fleet Telemetry | `active_route_destination` | Requires `vehicle_location` |

`vehicle_data_cached` never contains `drive_state`. Heliora does not call `wake_up`. There is **no continuous 20 s polling**. The route is fetched once per new route; Google / Waze / HERE / TomTom / OSM and the UAE graph cover the rest of the drive.

`tesla_fleet_nav.py` + `TeslaFleetNavProvider` (`source=tesla_fleet`):

1. Prefer Fleet Telemetry with only `RouteLine`, `DestinationLocation`, and `DestinationName`, `interval_seconds` 21600, on-change delivery (no `resend_interval_seconds`). A tiny relay serves the latest JSON. A destination / RouteLine change is a new route.
2. Otherwise one `vehicle_data` call with `endpoints=drive_state;location_data` when gear leaves Park, and again only when the driver sets `HelioraTeslaFleetRefreshNow`. Destination change is not polled without telemetry.
3. Decode `RouteLine` when present and map-match onto the UAE graph. Destination-only falls back to UAE graph / Google routing.
4. Expired token or budget hard-stop: provider confidence 0; fusion falls back to the other maps.

### Monthly budget

`HelioraTeslaFleetBudgetUSD` defaults to **10**. Heliora counts billable `vehicle_data` requests and telemetry signals, estimates cost at Tesla's published rates (500 data requests / $1, 150,000 streaming signals / $1, 1,000 commands / $1, 50 wakes / $1), and refuses further Fleet calls once the next call would reach the budget. Auth / token refresh is free and is not counted. Wakes are never issued.

Expected cost at **4 routes/day** (30 days, 120 routes):

| Mode | Billable events | Estimated USD / month |
|---|---|---|
| Telemetry, 3 route fields, once per route | 360 signals | **$0.0024** |
| `vehicle_data` once per route | 120 data requests | **$0.24** |
| `vehicle_data` once per route + 1 driver refresh/day | 150 data requests | **$0.30** |

All of these sit inside the $10 monthly credit. The old 20 s poll would have been about 180 `vehicle_data` calls per driving hour and could exhaust the credit.

UAE / Middle East Fleet API base URL: `https://fleet-api.prd.eu.vn.cloud.tesla.com`. Some Middle East accounts have historically been reported on the NA host; set `HelioraTeslaFleetAudience` if `GET /api/1/users/region` says otherwise.

### Fleet on-device setup (no account is created in this branch)

1. Create a Tesla developer app at [developer.tesla.com](https://developer.tesla.com/). Store client id/secret in `HelioraTeslaFleetClientId` / `HelioraTeslaFleetClientSecret`.
2. Host the app public key and register the partner account on the EU base URL.
3. OAuth with scopes `openid offline_access vehicle_device_data vehicle_location`. Store the access token in `HelioraTeslaFleetToken` and the refresh token in `HelioraTeslaFleetRefresh`. Never hardcode tokens.
4. Virtual key pairing is required for Fleet Telemetry config and commands. Reading `vehicle_data` needs the location scope; streaming `RouteLine` also needs the virtual key and firmware 2024.26+.
5. Optional tiny relay: configure the vehicle once with only `RouteLine`, `DestinationLocation`, and `DestinationName` at `interval_seconds` 21600. Point `HelioraTeslaFleetRelayUrl` at the relay JSON.
6. Set `HelioraTeslaFleetNav` and `HelioraTeslaFleetVin`. Leave `HelioraTeslaFleetBudgetUSD` at 10 unless the owner raises it.
7. To re-read the screen route mid-drive, set `HelioraTeslaFleetRefreshNow`.

Pricing (Tesla billing docs): pay per use. Streaming 150,000 signals / $1, data requests 500 / $1, wakes 50 / $1, commands 1,000 / $1. Each account gets a **$10 monthly discount** that covers typical personal use. Default billing limit is 0 until a payment method and limit are set. Auth calls are free. UAE is not in Tesla's published billing-limit country list; confirm payment setup in the developer dashboard.

## Offline UAE graph

Built from Geofabrik `gcc-states-latest.osm.pbf` (ODbL): motorable ways across the UAE, plus residential streets inside Dubai / Abu Dhabi / Sharjah boxes. Compact gzip on the comma four.

| Metric | Value |
|---|---|
| Nodes | 194902 |
| Directed edges | 364979 |
| Downtown Dubai → Business Bay | 515 m, 13 steps, 3 turns |
| Downtown Dubai → Dubai Marina | 19.4 km, 97 steps, 15 turns |

The router snaps to well-connected junctions and honours oneways. Turn modifiers come from successive edge bearings, so city routes are real turns, not waypoint hops.

## MAPS

Multi-source fusion lives in `openpilot/selfdrive/heliora/mapfusion/`. Flag `HelioraMapFusion` (default ON). Tesla screen nav stays primary for the active route. Google, Waze, HERE, TomTom, and OSM are extra voters.

### Common schema

Each provider returns a `MapSnapshot`: route geometry, maneuvers, speed limit, traffic speed, incidents (`accident`, `closure`, `hazard`, `pothole`, `roadworks`, `object`, `jam`), and speed cameras.

### Providers

| Source | How | Config |
|---|---|---|
| Tesla screen nav | CAN `0x238` / DAS ACTIVE_NAV | `HelioraTeslaNav` |
| Tesla Fleet route | Fleet API `vehicle_data` destination + optional telemetry `RouteLine` relay | `HelioraTeslaFleetNav`, token/refresh/VIN params |
| Google Maps | Routes API `POST https://routes.googleapis.com/directions/v2:computeRoutes` with `routingPreference=TRAFFIC_AWARE`; Roads API `GET https://roads.googleapis.com/v1/speedLimits` | `HelioraGoogleMapsKey` or env `HELIORA_GOOGLE_MAPS_KEY`. Never hardcoded. |
| Waze | Official Waze for Cities / Partner JSON feed only (`alerts`, `jams`, `irregularities`). Deep-link destination import `https://waze.com/ul?ll=lat,lon&navigate=yes`. | `HelioraWazeFeedUrl`, `HelioraWazeDeepLink` |
| HERE | Traffic API v7 `https://data.traffic.hereapi.com/v7/incidents` | `HelioraHereKey` or `HELIORA_HERE_KEY` |
| TomTom | Traffic Incidents v5 `https://api.tomtom.com/traffic/services/5/incidentDetails` | `HelioraTomTomKey` or `HELIORA_TOMTOM_KEY` |
| OSM | Offline UAE graph + `highway=speed_camera` bundle (`data/uae_speed_cameras.json`, 1478 UAE cameras from the GCC extract) | always available offline |

Unofficial Waze live-map endpoints are not used.

### On-device setup

**Google.** Create a Google Cloud project with billing enabled, enable Routes API and Roads API, and put the key in `HelioraGoogleMapsKey`. The key requires a Google Cloud billing account. Heliora caches responses and rate-limits Google calls to stay inside the free monthly quota. Roads `speedLimits` is a separate SKU and may need an Asset Tracking license; if that call fails, other voters still supply limits.

**Waze for Cities.** Apply at the Waze for Cities partner program, wait for polygon approval, then Partner Hub → Toolbox → Waze Data Feed. Copy the JSON feed URL (`format=1`) into `HelioraWazeFeedUrl`. Optional: paste a phone share link into `HelioraWazeDeepLink` to import the destination. Feed updates about every 2 minutes.

**HERE / TomTom.** Create free-tier keys and store them in `HelioraHereKey` / `HelioraTomTomKey`.

**Hotspot / offline.** comma four uses the phone hotspot. Failed HTTP falls back to the last cached snapshot (marked stale, lower confidence) and the offline OSM graph + camera bundle.

### Fusion rules

- Confidence-weighted vote with freshness decay (half-life 90 s). Stale snapshots lose weight. Incidents older than 10 minutes are dropped.
- Agreement between sources raises confidence.
- Speed limit is the lowest confident vote: never exceed the limit. A camera within 250 m caps to the camera limit when known.
- Incidents within 300 m cause an early comfort slow-down and may propose a lane change.
- A closure vote can mark the route closed and ask for the alternate route.
- Map data may lower set speed and pick lanes. Map-only decel is comfort-bounded (about −0.8 m/s²). Map data never triggers hard braking on its own and never overrides vision, radar, or DAS.

## Params

Master `HelioraFSD` and the per-feature flags default **ON** because the FSD scenario sims passed. Speed-affecting UAE caps that pre-existed on `feature/uae` stay at their previous defaults.

| Param | Default | Meaning |
|---|---|---|
| `HelioraFSD` | 1 | Master |
| `HelioraFSDTrafficControl` | 1 | Lights, stop lines, stop signs, creep, green chime. Default ON after the 47-scene non-holdout traffic suite (`scripts/holdout_gate.sh traffic`) |
| `HelioraFSDYield` | 1 | Stop / yield / roundabout |
| `HelioraFSDAutoLaneChange` | 1 | Propose LC; execute after indicator |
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
| `HelioraTeslaNav` | 0 | ON after on-device `0x238` confirmation |
| `HelioraTeslaFleetNav` | 0 | Fleet API / telemetry screen route |
| `HelioraTeslaFleetToken` | "" | Fleet API access token |
| `HelioraTeslaFleetRefresh` | "" | Fleet API refresh token |
| `HelioraTeslaFleetVin` | "" | Vehicle VIN |
| `HelioraTeslaFleetRelayUrl` | "" | Optional telemetry relay for `RouteLine` |
| `HelioraTeslaFleetBudgetUSD` | 10.0 | Monthly Fleet spend hard-stop |
| `HelioraTeslaFleetRefreshNow` | 0 | Driver trigger for one extra `vehicle_data` fetch |
| `HelioraMapFusion` | 1 | Multi-source map fusion |
| `HelioraGoogleMapsKey` | "" | Google Maps Platform key |
| `HelioraWazeFeedUrl` | "" | Waze for Cities JSON feed URL |
| `HelioraWazeDeepLink` | "" | Official Waze deep link destination |
| `HelioraHereKey` | "" | HERE API key |
| `HelioraTomTomKey` | "" | TomTom API key |

Runtime RX params written by `card`: `HelioraDASTrafficLight`, `HelioraDASStopLineM`, `HelioraWipersActive`, DAS side/cross/FCW/stalk flags, Tesla nav fields.

Alpha longitudinal (`openpilotLongitudinalControl`) is required for the overlay to change speed. Lateral desires still apply with stock ACC.

## Navigation

Priority: Tesla CAN nav (when `0x238` is seen) → Tesla Fleet `RouteLine` / destination route → openpilot `navd` / Mapbox → offline UAE graph → other fusion maneuvers. `HelioraFSDNav` starts `navd` even if `NavigationEnabled` is off. Desires map to openpilot `Desire.turnLeft` / `turnRight` / `keepLeft` / `keepRight` / lane-change. Lane changes still wait for the indicator.

## Sims

Harness: `tools/heliora_sim` from `sim/full` plus `cloud/vision-sim` GPU helpers. FSD closed-loop scenarios: `tools/heliora_sim/fsd_scenarios.py` on the 100 Hz Model Y plant (`physics.py`).

Command:

```bash
PYTHONPATH=. python3 tools/heliora_sim/fsd_scenarios.py
```

Result: **52/52 PASS** (closed-loop FSD + Tesla nav + map fusion + Fleet RouteLine / route change / expired token / one fetch per route / budget hard-stop + offline Marina route).

Unit tests: `pytest openpilot/selfdrive/heliora/test_fsd_parity.py openpilot/selfdrive/heliora/test_tesla_nav.py openpilot/selfdrive/heliora/test_tesla_fleet_nav.py openpilot/selfdrive/heliora/mapfusion/test_mapfusion.py` plus existing UAE tests. **121 passed**.

## Tests still required on device

- Confirm `DAS_road` is present on the 2026 Model Y HW4 autopilot party bus in the car.
- Confirm whether `UI_driverAssistMapData` (`0x238`) is visible on the installed harness; then set `HelioraTeslaNav`.
- Confirm wiperSettings polarity.
- Supervised road test of stop-and-go, indicator-gated LC, and nav desires.
- Optional: paste Google / Waze / HERE / TomTom credentials and confirm hotspot fallback when the phone drops.
- Configure Tesla Fleet OAuth on device and confirm `drive_state.active_route_*` while a screen route is active. Confirm `RouteLine` only if a telemetry relay is running.
