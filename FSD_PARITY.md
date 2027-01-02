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

## What works on the real car

Checked against the code and six minutes of public recorded drives: an HW4 Model 3 (2025) and a Model Y, both with the same comma harness. No public drive of a 2026 Model Y exists, so confirm with `heliora_healthcheck.sh --parked`, which lists what does not work on the car it runs on.

**Speed control is the biggest switch.** Heliora can change the car's speed only when `alpha longitudinal` is on, in the comma's developer settings. It is off after an install, because openpilot warns that it may disable automatic emergency braking (see below). While it is off, Tesla's cruise control sets the speed, and every row marked *speed control* does nothing. The home screen then says "speed control off: only steers".

Status key: **works** = acts with speed control off too. **speed control** = works once that is on. **model** = the driving model does it, Heliora adds nothing. **not working** = the code exists, but nothing on this car feeds it. **impossible** = blocked by the panda or the car.

| FSD capability | Status | What happens on the car |
|---|---|---|
| Traffic lights | speed control | The driving model stops by itself. `DAS_road` also gives Tesla's own light color and stop line distance from 100 to 250 m away. The line counts once it has come closer by as much as the car drove, over 5 m. Heliora adds braking only when a comfortable stop needs it (1 m/s²), so on the recorded drives it matches the model. |
| Green-light chime | works | Tesla's light turning green, or the driving model wanting to go while the driver waits first in line. |
| Creeping | speed control | Below about 1.2 m/s, creeps to 3.5 m before the line. |
| Stop signs | speed control | The object detector finds the sign, `heliora/stop_signs.py` stops the car and holds it until the driver taps the accelerator (`HelioraStopSigns`). In simulation it stops in time up to 40 km/h by day and 30 km/h at night. Tesla never reports stop signs here: `DAS_longCollisionWarning` always reads 15, "not available". |
| Yield / give way | speed control | Slows to 25 km/h for a give way sign that the camera sees or the map has (284 in the UAE). The detector was not made for these signs and misses most of them, so the map matters more. It stops at the sign when the object detector (off by default) sees somebody about to cross, and then waits for the driver's tap. A fast car from the side is mostly seen too late, so the driver must look. Yielding at mapped roundabouts is below. |
| Lane changes | works | The indicator starts one after a second, without a nudge (from sunnypilot). It waits for a clear blind spot, does not cross the edge of the road, and one indicator gives one change. While Tesla's blind spot warning is missing or frozen, only a nudge starts a change. With speed control and the object detector on, the car also matches the speed of the cars ahead in that lane, and lets a car beside it pass. Heliora also proposes changes for a slow car ahead or the route. The driver must use the indicator. |
| Blind-spot checks | works | Tesla's blind spot warnings block and abort lane changes. Tesla's "free lane" signal can only stop an offer to overtake, because it has contradicted those warnings on recorded drives. |
| Turning at junctions | works | Below 32 km/h the indicator asks the driving model to turn (from sunnypilot), unless there is another lane on that side. On the recorded drives this covered every turn. |
| Navigate-on-route, exits | works | Needs a destination set in comma connect. The route on Tesla's screen is not visible to the comma: `0x238` is absent from every drive checked. |
| Unprotected left/right | partly, speed control | Needs the object detector, which is off by default. Before a left turn, the car stops for oncoming vehicles that the cameras see. Without a traffic light it then stays there until the driver taps the accelerator, and so it does whenever it stands at a turn. In simulation it avoids 30 of 36 oncoming cars at 40 to 60 km/h. It may also wait for parked cars on the other side. **Vehicles from the side at speed are out of sight of the cameras until too late, so when joining another road the driver must judge the gap.** |
| U-turns | speed control | The route slows to 12 km/h and requests a left turn. Tight ones depend on the driving model. |
| Roundabouts, left priority | speed control | From the map: slows on approach, yields to a car in the left blind spot. |
| Pedestrians, cyclists, animals | speed control | The driving model brakes by itself. `HelioraObjectDetector` (off by default) adds earlier braking. It is the public YOLOX-Nano, unchanged, and looks up to 10 times a second, see `tools/heliora_object_det/README.md`. |
| Cones, construction, debris | partly, off by default, simulation only | With the object detector on, the car brakes for cones and debris in its way, slows down in roadworks and, with the lateral buffer on, moves over inside the lane. It sees cones from about 45 m and debris from about 25 m, which is too late to stop above 40 km/h. Barriers and delineator posts are not seen. |
| Potholes | not working | Nothing detects them. Map incidents can slow the car. |
| Emergency vehicles | works | Google's YAMNet listens for sirens on the comma's microphone and the driver gets an alert. With speed control on, the car also slows by 20 km/h, at 0.8 m/s² at most and for half a minute at most. One microphone can't tell where the siren is, so Heliora never stops or changes lanes for it. Quiet sirens under loud driving noise are missed. |
| Double-parked cars, narrow roads with oncoming traffic | not working | Nothing detects them. The driving model steers around some of them. |
| Merge / zipper | speed control | Simulation only. Joins at the speed limit with the object detector on, and 10 km/h below it otherwise, because then nothing measures the cars ahead in the other lane. Eases off when the lane lines ahead run together and there is no gap. The comma can't see behind: a fast car from behind is known only once Tesla's blind spot warning reports it. |
| School zones | speed control | From the map. |
| School buses | speed control | The stop sign on the side of a yellow bus stops the car 14 m before it, until the driver taps the accelerator. The sign is small, so it is seen late: in simulation the car stops 1 to 5 m before it at 30 km/h, and only slows at 40 and 50. On public photos yellow school buses are told apart from other buses, but no recorded drive had a stop arm. |
| Speed profiles, follow distance | speed control | openpilot's driving personality sets the distance. |
| Auto max speed | speed control | Never above Tesla's fused limit or the map limit. It brakes gently down to a lower limit. |
| Rain | speed control | Caps at 80 km/h when the wipers keep moving for 10 s (`DAS_bodyControls`). v6 used `UI_warning.wiperSettings`, which reads the same in dry weather, so it saw rain on every drive. |
| Fog, dust, glare, dirty lens | speed control | The road camera loses contrast around the horizon (`visibility.py`, no model). If that lasts 4 to 8 s, the driver gets an alert and the speed is capped at 80 km/h, or 60 km/h when the view is below about 100 m. The alert works without speed control. Darkness alone does not count. |
| Driver unresponsive | speed control | openpilot slows down, Heliora continues to a stop. It cannot switch on the hazard lights. |
| Driver monitoring | works | openpilot's timing, unchanged. |
| Toll gates | speed control | From the map: no stop, no lane change. |
| Start from park, Autopark, Summon | impossible | See below. |

### Automatic emergency braking with speed control on

What the code guarantees, in `opendbc/safety/modes/tesla.h`:

- The panda watches Tesla's own `DAS_control`. While Tesla signals emergency braking (`DAS_aebEvent` = 1), the panda passes Tesla's braking to the car and blocks openpilot's.
- openpilot can never send an emergency braking event itself.

What is not known: whether Tesla's computer still triggers it while openpilot controls the speed. None of the recorded drives contains an emergency braking event, so nobody has confirmed it for this car. Tesla's other uses of that message, such as pedal misapplication, are not passed on. Treat automatic emergency braking as possibly unavailable while speed control is on.

### What this hardware cannot close

- **Indicators.** Tesla's indicator request (`0x3E9`) does cross the comma's harness, but the panda refuses to send it, and Heliora does not weaken the panda. The driver uses the stalk.
- **Hazard lights, gear, parking, Summon.** Same reason.
- **Seeing to the sides and back.** The comma four has two road cameras facing forward. Tesla's blind spot warning is the only view to the side, and it does not reach far enough to judge crossing traffic or fast cars from behind.
- **The size of the driving model.** FSD runs on Tesla's far stronger computer. The only stock way to a bigger openpilot model is comma's external GPU, chestnut.

## Impossible through comma — exact reasons

Panda `tesla_init` TX list is only DAS_steeringControl, DAS_control, and APS_eacMonitor. `tesla_tx_hook` rejects any other address. Gear, park, summon, hazards, and blinkers are not on that list. Weakening that list is out of scope.

1. **Start from park** — `DI_gear` / park brake are RX. Closest: stay stopped until the driver selects Drive and engages openpilot.
2. **Autopark** — `DI_autoparkState` is readable; panda latches `tesla_autopark` and blocks openpilot TX. Closest: stay silent; driver uses stock Autopark.
3. **Summon** — `DAS_summonAvailable` is readable. Summon needs gear/park/body commands and Tesla phone-key auth. Closest: display availability.
4. **Actually Smart Summon** — parking-lot FSD with occupancy nets and gear control. Closest: supervised low-speed stop-and-go after the driver has already selected Drive on a mapped road.
5. **Command hazards** — `DAS_hazardLightRequest` (`0x3E9`) is visible on the autopilot bus, but is not TX-whitelisted. Closest MRM: slow to a stop.
6. **Command blinkers** — `DAS_turnIndicatorRequest` (`0x3E9`) is visible on the autopilot bus, but is not TX-whitelisted. Heliora announces the lane change; the driver taps the stalk.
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
| `DAS_turnIndicatorRequest` + `Reason` | `0x3E9` (1001) `DAS_bodyControls` | `tesla_model3_vehicle.dbc` transmitter `VEH`; `tesla_can.dbc` sender `XXX` | Seen on the autopilot-party bus (bus 2) at 2 Hz on recorded drives of the HW4 Model 3 and the Model Y. | No. Panda TX whitelist is only `0x488`, `0x2b9`, `0x27D`. Forwarding or modifying `0x3E9` would require weakening safety, which this branch does not do. |
| `DAS_hazardLightRequest` | `0x3E9` | Same message | Same as above | No. |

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
| `HelioraFSDAutoLaneChange` | 1 | Propose LC; the indicator alone starts a lane change, or a turn below 32 km/h |
| `HelioraFSDNav` | 1 | Nav desires + offline router; also starts `navd` |
| `HelioraFSDVRU` | 1 | Ped / cyclist / animal stop |
| `HelioraFSDConstruction` | 1 | Cones, debris, roadworks, pothole cap |
| `HelioraFSDWeather` | 1 | Wiper, fog and poor visibility caps, and the visibility alert |
| `HelioraFSDMRM` | 1 | Unresponsive slow-to-stop |
| `HelioraFSDSpeedProfileEnable` | 1 | Chill / Standard / Hurry |
| `HelioraFSDSpeedProfile` | 1 | 0 Chill, 1 Standard, 2 Hurry |
| `HelioraFSDFollowSeconds` | 0.0 | 0 = profile default |
| `HelioraFSDSchool` | 1 | School zone / bus |
| `HelioraFSDMerge` | 1 | Joining a road, and a lane that ends |
| `HelioraFSDNarrow` | 1 | Narrow / oncoming |
| `HelioraFSDPassAround` | 1 | Double-parked |
| `HelioraFSDEmergency` | 1 | Listens for sirens, alerts and slows down |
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

Default 1 means switched on, not that it can act: see "What works on the real car".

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

Result: **53/53 PASS** (closed-loop FSD + Tesla nav + map fusion + Fleet RouteLine / route change / expired token / one fetch per route / budget hard-stop + offline Marina route).

Unit tests: `pytest openpilot/selfdrive/heliora/test_fsd_parity.py openpilot/selfdrive/heliora/test_tesla_nav.py openpilot/selfdrive/heliora/test_tesla_fleet_nav.py openpilot/selfdrive/heliora/mapfusion/test_mapfusion.py` plus existing UAE tests. **121 passed**.

Recorded drives: `tools/heliora_sim/replay_can.py` runs a Tesla log through the car port and the whole speed planner, with the overlay on and off, and prints every second in which the overlay brakes harder.

These scenarios give the overlay its signals directly, so they show the logic works, not that the car sends the signals. That is why v6 passed all of them and still drove like openpilot.

## Tests still required on device

- Run the parked check and read its `NOT WORKING` lines.
- Supervised road test of stop-and-go, lane changes with the indicator, turns with the indicator, and route directions.
- Whether Tesla's emergency braking still triggers with speed control on. Do not try this on the road.
- Optional: paste Google / Waze / HERE / TomTom credentials and confirm hotspot fallback when the phone drops.
- Configure Tesla Fleet OAuth on device and confirm `drive_state.active_route_*` while a screen route is active. Confirm `RouteLine` only if a telemetry relay is running.
