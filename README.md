# Heliora — personal openpilot fork for 2026 Tesla Model Y (UAE)

Private fork of [commaai/openpilot](https://github.com/commaai/openpilot) `master` (8acf040, the source of the openpilot v1.0.1 nightly-dev build), with `opendbc` vendored as plain files so this repo is self-contained.

**Roadmap**

1. Car recognition fix — **done** (`master`). Adds the steering (EPS) firmware `TeMYG4_Main_0.0.0 (92),Y4OC003.11.2` of the 2026 Model Y to the Model Y fingerprint list, so the car is no longer detected as MOCK ([commaai/opendbc#4219](https://github.com/commaai/opendbc/pull/4219)).
2. Camera lateral offset (`CameraOffset`) — **integrated** (default `0.0` / OFF). Compensates for an off-centre mount via ground-plane image-transform shear in `modeld` (range `-0.3` to `+0.3` m), ported from [sunnypilot PR #1614](https://github.com/sunnypilot/sunnypilot/pull/1614) (MIT License).
   - Positive value shifts the car left (toward the left lane line); negative value shifts right.
   - Set over SSH: `echo -n 0.05 > /data/params/d/CameraOffset` (reset to `0.0` to disable).
3. Adjacent-vehicle lateral buffer (`HelioraLateralBuffer`) — **integrated** (default OFF; toggleable in Driving settings or via `echo -n 1 > /data/params/d/HelioraLateralBuffer`). Uses Tesla blind-spot CAN signals (`DAS_status.DAS_blindSpotRearLeft` / `DAS_blindSpotRearRight`) and `modelV2` lane-line/road-edge geometry to shift `0.30` m away from a vehicle alongside, `0.40` m on Tesla's stronger warning and up to `0.50` m on its side-collision warning, at `≤ 0.20 m/s`, disabled below `15 km/h`, during lane changes, when both sides are occupied, or when the opposite lane line (`< 1.35 m`) or road edge (`< 1.45 m`) is close. No panda safety or steering torque/angle limits are modified.
4. Longitudinal safety overlay (`HelioraLongitudinalSafety`) — **integrated** (default OFF). Adds to the stock plan's braking and never takes from it. Makes room for vehicles that cut in close, eases off for people at the edge of the road, escalates braking to the Tesla allowed floor (`-3.48 m/s^2`) when stopping distance or TTC is insufficient, and raises FCW. Panda safety limits and driver override are unchanged.
5. UAE localisation — **integrated** (not yet tested on the car). Details below.
6. FSD-parity overlays — see `FSD_PARITY.md` for what works on the real car. Master param `HelioraFSD` follows the feature docs. Tesla Fleet nav stays default OFF. Tesla panda TX is unchanged.
7. Laneless / faded-line steering — model path remains the steering source; Heliora lateral features degrade to road edges, Tesla DAS CAN, and adjacent vehicles when paint is missing. See `LANELESS.md`.
8. Simulator plus fine-tuning of the driving model on an RTX 3090. The car keeps the genuine device driving model.
9. Red lights — as in [sunnypilot](https://github.com/sunnypilot/sunnypilot), the driving model stops for lights the camera sees, and Tesla's own light data can add braking. See `docs/RED_LIGHTS.md`.
10. Lane changes and turns from the indicator alone — sunnypilot's, without a nudge. `openpilot/selfdrive/heliora/sunnypilot/` holds sunnypilot's code for these and its green light chime.

This project uses software from Haibin Wen and SUNNYPILOT LLC and is licensed under a custom license requiring permission for use.


### UAE localisation (`feature/uae`)

All items sit behind `HelioraUAE` (default ON). Anything that changes speed is OFF by default and has its own param.

| Param | Type | Default | Effect |
|---|---|---|---|
| `HelioraUAE` | bool | `1` | Master switch for the passive UAE items: speed-limit sign on the driving screen and the keep-right hint. |
| `HelioraUAESpeedLimitKph` | int | `0` | Runtime value written by `card`: the speed limit the Tesla reports, in km/h (`0` = unknown). Cleared on manager start. |
| `HelioraUAESpeedLimitControl` | bool | `0` | Caps openpilot's cruise target at the posted limit + offset. Only acts when openpilot longitudinal control (alpha longitudinal) is enabled; with the car's own ACC, openpilot cannot change speed. |
| `HelioraUAESpeedLimitOffsetKph` | int | `0` | Offset added to the limit for that cap, clamped to [-20, 20]. Default 0 means never above the posted limit. |
| `HelioraUAECurveSlowdown` | bool | `0` | Conservative curve / roundabout slow-down: CurveSpeed lateral-accel threshold 2.8 -> 2.3 m/s², lookahead 6 -> 7 s. Only acts with openpilot longitudinal control. |
| `HelioraUAECameraSigns` | bool | `1` | Passive camera UAE sign recognition and CAN/camera/map fusion (`feature/uae-perception`). |
| `HelioraUAESignDetector` | bool | `0` | Opt-in UAE ONNX sign detector on the road camera. Default OFF. When enabled, `uae_signd` fuses CAN + camera + OSM and writes `HelioraUAEFusedLimitKph`. |
| `HelioraUAEFogSpeedControl` | bool | `0` | Opt-in 80 km/h cap on fog VMS gantries. |
| `HelioraUAESchoolZoneControl` | bool | `0` | Opt-in school-zone cap. |
| `HelioraUAERoundaboutYield` | bool | `0` | Opt-in roundabout approach slowdown. |
| `IsMetric` | bool | now `1` | km/h by default (was mph). |
| `HelioraMultiCam` | bool | `0` | Tesla HW4 multi-camera tap-box daemon (`feature/multicam`). |
| `HelioraMultiCamTapboxAddr` | string | `192.168.77.2:5810` | Tap-box address for multi-camera frames. |

- Speed limit source: `DAS_status` (0x39B) on the autopilot party bus, signals `DAS_fusedSpeedLimit` (map + vision) with fallback to `DAS_visionOnlySpeedLimit`; units from `DI_state.DI_speedUnits`. Held for 3 s across brief dropouts.
- Keep-right hint (display only, never a lane change): posted limit >= 100 km/h, a lane detected to the right (model lane lines / road edge), speed more than 20 km/h below the limit, no blinker, for 4 s.
- Following distance unchanged: openpilot's relaxed and standard personalities use the same 1.45 s gap.
- Right-hand traffic: UAE drives on the right and the Model Y is left-hand drive; openpilot's `IsRhdDetected` is about the steering-wheel side and stays false.
- Set a param over SSH, e.g. `echo -n 1 > /data/params/d/HelioraUAESpeedLimitControl`.
- Tests: `pytest openpilot/selfdrive/heliora/test_uae.py`.
- Perception tests: `pytest openpilot/selfdrive/heliora/test_uae_perception.py`. See `docs/UAE_PERCEPTION_RULES.md`.

### Multi-camera (`feature/multicam`)

`HelioraMultiCam` (default OFF) starts `openpilot.system.heliora_multicam.daemon`, which receives Tesla HW4 camera frames from the tap-box and publishes VisionIPC streams 4–11 plus `helioraMultiCamState`. This changes the cereal schema, so cereal, msgq, and the C++/Python extensions must be rebuilt for aarch64.

> Development fork. Not reviewed by comma.ai. Test carefully, and keep supervising the car at all times.

---

<div align="center" style="text-align: center;">

<h1>openpilot</h1>

<p>
  <b>openpilot is an operating system for robotics.</b>
  <br>
  Currently, it upgrades the driver assistance system in 325+ supported cars.
</p>

<h3>
  <a href="https://docs.comma.ai">Docs</a>
  <span> · </span>
  <a href="https://docs.comma.ai/contributing/roadmap/">Roadmap</a>
  <span> · </span>
  <a href="https://github.com/commaai/openpilot/blob/master/docs/CONTRIBUTING.md">Contribute</a>
  <span> · </span>
  <a href="https://discord.comma.ai">Community</a>
  <span> · </span>
  <a href="https://comma.ai/shop">Try it on a comma four</a>
</h3>

Quick start: `bash <(curl -fsSL openpilot.comma.ai)`

[![openpilot tests](https://github.com/commaai/openpilot/actions/workflows/tests.yaml/badge.svg)](https://github.com/commaai/openpilot/actions/workflows/tests.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![X Follow](https://img.shields.io/twitter/follow/comma_ai)](https://x.com/comma_ai)
[![Discord](https://img.shields.io/discord/469524606043160576)](https://discord.comma.ai)

</div>

<div align="center">
  <a href="https://youtu.be/nO-Zst9sWQY" title="Introducing openpilot 1.0"><img src="https://github.com/user-attachments/assets/927ba440-652b-4237-815d-94bccb292748" alt="Introducing openpilot 1.0" width="100%"></a>
</div>


## Using openpilot in a car

To use openpilot in a car, you need four things:
1. **Supported Device:** a comma four, available at [comma.ai/shop/comma-four](https://comma.ai/shop/comma-four).
2. **Software:** The setup procedure for the comma four allows users to enter a URL for custom software. Use the URL `openpilot.comma.ai` to install the release version.
3. **Supported Car:** Ensure that you have one of [the 325+ supported cars](docs/CARS.md).
4. **Car Harness:** You will also need a [car harness](https://comma.ai/shop/car-harness) to connect your comma four to your car.

We have detailed instructions for [how to install the harness and device in a car](https://comma.ai/setup). Note that it's possible to run openpilot on [other hardware](https://blog.comma.ai/self-driving-car-for-free/), although it's not plug-and-play.


### Branches

Running `master` and other branches directly is supported, but it's recommended to run one of the following prebuilt branches:

| comma four branch      | comma 3X branch        | URL                                    | description                                                                         |
|------------------------|------------------------|----------------------------------------|-------------------------------------------------------------------------------------|
| `release-mici`         | `release-tizi`         | openpilot.comma.ai                     | This is openpilot's release branch.                                                 |
| `release-mici-staging` | `release-tizi-staging` | openpilot-test.comma.ai                | This is the staging branch for releases. Use it to get new releases slightly early. |
| `nightly`              | `nightly`              | openpilot-nightly.comma.ai             | This is the bleeding edge development branch. Do not expect this to be stable.      |
| `nightly-dev`          | `nightly-dev`          | installer.comma.ai/commaai/nightly-dev | Same as nightly, but includes experimental development features for some cars.      |

For [chestnut](https://comma.ai/shop/chestnut), use the following installer URLs:

| branch                       | URL                                                        | description                                                                         |
|------------------------------|------------------------------------------------------------|-------------------------------------------------------------------------------------|
| `nightly-chestnut`           | installer.comma.ai/commaai/nightly-chestnut                | This is the bleeding edge development branch. Do not expect this to be stable.      |
| `nightly-chestnut-dev`       | installer.comma.ai/commaai/nightly-chestnut-dev            | Same as nightly, but includes experimental development features for some cars.      |

## To start developing openpilot

openpilot is developed by [comma](https://comma.ai/) and by users like you. We welcome both pull requests and issues on [GitHub](https://github.com/commaai/openpilot).

* Join the [community Discord](https://discord.comma.ai)
* Check out [the contributing docs](docs/CONTRIBUTING.md)
* Check out the [openpilot tools](tools/)
* Code documentation lives at [docs.comma.ai](https://docs.comma.ai)
* Information about running openpilot lives on the [community wiki](https://github.com/commaai/openpilot/wiki)

Want to get paid to work on openpilot? [comma is hiring](https://comma.ai/jobs#open-positions) and offers lots of [bounties](https://comma.ai/bounties) for external contributors.

## Safety and Testing

* openpilot observes [ISO26262](https://en.wikipedia.org/wiki/ISO_26262) guidelines, see [SAFETY.md](docs/SAFETY.md) for more details.
* openpilot has software-in-the-loop [tests](.github/workflows/tests.yaml) that run on every commit.
* The code enforcing the safety model is written in C, see [opendbc](https://github.com/commaai/opendbc#code-rigor) and [panda](https://github.com/commaai/panda#code-rigor) code rigor for more details.
* opendbc has software-in-the-loop [safety tests](https://github.com/commaai/opendbc/tree/master/opendbc/safety/tests) for every supported car.
* Internally, we have a hardware-in-the-loop [test suite](alfred.toml) that builds and tests openpilot on device.
* panda has additional hardware-in-the-loop [tests](https://github.com/commaai/panda/tree/master/tests/hitl).
* We run the latest openpilot in a testing closet containing 10 comma devices continuously replaying routes.

<details>
<summary>MIT Licensed</summary>

openpilot is released under the MIT license. Some parts of the software are released under other licenses as specified.

Any user of this software shall indemnify and hold harmless Comma.ai, Inc. and its directors, officers, employees, agents, stockholders, affiliates, subcontractors and customers from and against all allegations, claims, actions, suits, demands, damages, liabilities, obligations, losses, settlements, judgments, costs and expenses (including without limitation attorneys’ fees and costs) which arise out of, relate to or result from any use of this software by user.

**THIS IS ALPHA QUALITY SOFTWARE FOR RESEARCH PURPOSES ONLY. THIS IS NOT A PRODUCT.
YOU ARE RESPONSIBLE FOR COMPLYING WITH LOCAL LAWS AND REGULATIONS.
NO WARRANTY EXPRESSED OR IMPLIED.**
</details>

<details>
<summary>User Data and comma Account</summary>

By default, openpilot uploads driving data to our servers. You can also access your data through [comma connect](https://connect.comma.ai/). We use your data to train better models and improve openpilot for everyone.

openpilot is open source software, and users can disable data collection if they wish.

openpilot logs the road-facing cameras, CAN, GPS, IMU, magnetometer, thermal sensors, crashes, and operating system logs.
The driver-facing camera and microphone are only logged if you explicitly opt-in in settings.

By using openpilot, you agree to [our Privacy Policy](https://comma.ai/privacy). You understand that use of this software or its related services will generate certain types of user data, which may be logged and stored at the sole discretion of comma. By accepting this agreement, you grant an irrevocable, perpetual, worldwide right to comma for the use of this data.
</details>
