# Model Y Juniper HW4 camera-tap wiring and installation

Vehicle: 2026 Tesla Model Y Juniper, China-built, HW4, UAE, LHD assumed.
This guide is for a **non-destructive, reversible** tap. Nothing in this
document authorizes cutting Tesla coax, opening the HW4 computer, or
injecting power onto a camera line.

Confirm every connector on the VIN-specific Tesla Electrical Reference
before touching a plug. SOP revisions change fascia-camera population.

## 1. Camera locations (8 exterior)

| Camera | Location | Tesla service name |
|---|---|---|
| `front_main` | Windshield, above rear-view mirror | Far-field Forward Main |
| `front_wide` | Windshield, above rear-view mirror | Far-field Forward Wide |
| `pillar_left` / `pillar_right` | B-pillar applique | Camera - B-Pillar LH/RH |
| `repeater_left` / `repeater_right` | Front fender side-repeater lamp | Side Repeater Camera |
| `rear` | Above rear license plate | Backup / BUC |
| `front_bumper` | Front fascia above grille (Juniper) | Camera - Fascia / F-SVC |

Cabin camera is a separate interior coax and is **out of scope**.

Priority tap set (one quad deserializer): both repeaters + both B-pillars.

## 2. Harness routing (high level)

All exterior camera coaxes are 50 Ω, black, Tesla wire size **D302**, one
cavity per camera. They converge on the **car computer** behind the
passenger glovebox (HW4 board shares a liquid-cooled housing with the MCU).

Typical LHD path:

- Repeaters: fender → wheel liner → frunk harness → cabin bulkhead → car computer.
- B-pillars: applique → body harness → car computer.
- Windshield pair: header harness down the A-pillar → car computer.
- Rear: liftgate harness → car computer.
- Fascia: front fascia harness → frunk → car computer.

Tesla publishes an overlay procedure for repeater coax
(`Coax Cable - Side Repeater - Front - LH and RH (Overlay)`). That procedure
**cuts** the factory coax. Do **not** follow the cut step. Unplug at the
car-computer connector and insert a matched jumper + tap instead.

## 3. ECU connectors (LHD, cite Tesla Electrical Reference)

Computer-side plugs are **TE MATE-AX** mini-coax, not classic FAKRA.
Camera-side plugs are mixed FAKRA / Rosenberger / TE coax.

### Model Y SOP5 (`prog-201`) — typical Juniper baseline

| ECU connector | Colour | Tesla PN | TE / AMP | Cavities |
|---|---|---|---|---|
| **X870** Autopilot ECU | White | 1739637-01-A | 2-2357600-2 | 1: right repeater `+DAS83-A` → X824; 2: left repeater `+DAS82-A` → X823 |
| **X838** Autopilot ECU | Black | 1739638-00-A | 2-2343139-1 | 1: left B-pillar `+DAS80-B` → X822M; 2: main `+DAS86-B` → X885M; 3: backup `+BUC01-B` → X866M; 4: right B-pillar `+DAS81-A` → X817 |
| **X891** Autopilot ECU | Blue | 1739637-02-A | 2-2357600-3 | 1: cabin/selfie `+DAS90-B`; 2: wide `+DAS84-B` → X886M-3 |

Camera-side examples (SOP5):

| Connector | Camera | Colour | Tesla PN | Family |
|---|---|---|---|---|
| X823 / X824 | Repeaters | Blue | 1815179-02-A | TE FAKRA C-code, AMP 2307383-3, 0–6 GHz |
| X816 | Left B-pillar | White | 1517951-01-A | Rosenberger 59Z143-000-B |
| X817 | Right B-pillar | White | 1815125-01-B | AMP 2-2330270-2 |
| X896 | Front wide | White | 1090267-01-A | Rosenberger 59K27D-1M4Z4-B |
| X898 | Front main | Black | 1090267-00-A | Rosenberger 59K27D-1M4Z4-A |
| X885M / X822M | Inline FAKRA | Blue | 1780264-02-A | TE FAKRA C-code male AMP 2359320-3 |

Power / CAN (do **not** tap these for video):

- **X121** Sumitomo 6099-0400: LV feed + Party CAN
- **X120** Sumitomo 6099-0401: LV feed + Chassis/Vehicle CAN

### Fascia camera (Juniper, SOP7+ `prog-217`)

SOP5 reference did not publish X895. On SOP7:

| Connector | Role | Notes |
|---|---|---|
| **X895** Camera - Fascia | Green FAKRA E-code AMP 2307383-5, Tesla 1815179-04-A | Camera end |
| **X887F / X887M** | Fascia harness inline | D302 coax |
| **X892** Autopilot ECU (LHD) | Bordeaux MATE-AX AMP 2-2450841-4, Tesla 1739637-03-B | Cavity 1 `F-SVC-CAM-EX_P` `+DAS87-B` |

If the glovebox computer has no fascia plug, stop and re-identify the SOP
from the VIN electrical reference.

## 4. Safe non-destructive tap method

FPD-Link is a **bidirectional** 50 Ω coax: DC PoC + high-speed forward video
+ lower-speed backchannel. A resistor Y-split or a T-connector will destroy
the eye and can drop Tesla cameras (AEB / Autopilot / backup camera).

Required properties of each tap:

1. Through-path stays 50 Ω and **passes DC** so Tesla still powers the camera.
2. Coupled port is **AC-coupled** (series capacitor) so the tap-box cannot
   source or sink PoC.
3. Coupled port is **RX-only**. The tap-box deserializer backchannel
   transmitter stays disabled (`TapMode.IN_CAR_RX_ONLY`).
4. Insertion loss on the through path stays well under 1 dB at the link
   Nyquist (≈2.1 GHz for 4.16 Gbps, ≈3.8 GHz for 7.55 Gbps).
5. Connector family matches **that** cavity (MATE-AX at the computer,
   FAKRA/Rosenberger at camera or inline joints).

Preferred mechanical method:

1. Photograph every computer camera plug before unplugging.
2. Unplug **one** MATE-AX camera connector (start with X870 repeaters).
3. Insert a short OEM-family jumper: computer ↔ tap fixture ↔ harness.
4. The tap fixture is a 50 Ω directional coupler (or a purpose-built
   FPD-Link tap with DC-pass / AC-tap), **not** a passive T.
5. Route the coupled outputs to the deserializer FAKRA/MATE-AX inputs.
6. Re-seat the factory connector until the latch clicks. Confirm backup
   camera, Autopilot camera views, and repeater view on the Tesla screen
   **before** driving.

Do not:

- Cut D302 coax.
- Power cameras from the Jetson.
- Enable I2C pass-through while Tesla is connected.
- Share a ground loop through a cheap USB charger bonded to chassis in a
  second place.

Passive directional couplers sold for 50 Ω RF (for example Mini-Circuits
ZADC-10-63-S+, 2.5–6 GHz) are a **lab starting point**. They do not include
MATE-AX connectors, PoC inductors, or automotive retention. Treat in-car
lock as **unverified** until the used-repeater bench test and a one-camera
in-car trial succeed with Tesla cameras still healthy.

## 5. Fuse and power plan

Juniper LV is **not** 12 V lead-acid.

| LV battery (Tesla service manual) | Nominal | Capacity |
|---|---|---|
| 2024+ Model Y AP4 Li-ion | 16 V (≈15.5 V operating) | 6.9 Ah |
| Some Juniper builds | 14.4 V | 12 Ah |

Measure the car's LV rail with a meter before choosing a DC-DC. The HW4
repeater housing is marked **16 V / 0.9 W**.

Tap-box power (isolated from camera PoC):

1. Use a fused accessory circuit or a dedicated fuse tap on an **ignition /
   accessory** LV feed, not a permanent always-hot tap that can flatten the
   6.9 Ah pack.
2. Fuse at **5 A** for Orin Nano Super, **7.5–10 A** for Orin NX, located
   within 15 cm of the tap.
3. Feed a wide-input buck-boost that accepts **9–20 V** (covers 14.4 V and
   16 V packs) and outputs the Jetson barrel voltage (typically 19 V).
4. Add ignition sense and a 30 s shutdown timer so the Jetson halts cleanly
   when the car sleeps.
5. Ground the DC-DC to the same LV ground point as the accessory circuit.
   Do **not** ground through a camera coax shield.
6. Keep the Jetson USB-C Ethernet link on the isolated `192.168.77.0/24`
   subnet already used by the tap-box service.

Camera PoC stays on Tesla's HW4 computer. The tap fixture must not have a
PoC injector enabled.

## 6. Install sequence (priority 4-camera)

1. Complete the used-repeater checklist (`REPEATER_CAMERA_CHECKLIST.md`).
2. Buy deserializer hardware only after the serializer marking is known.
3. Bench-power the Jetson + deserializer. Confirm `/dev/video*` nodes.
4. In the car, parked, LV connected: tap **one** repeater. Confirm Tesla
   still shows that camera and the Jetson locks.
5. Add the second repeater, then the two B-pillars.
6. Only after side cameras are stable, consider main / wide / rear / fascia.
7. Mount the Jetson in the passenger footwell or under-glovebox area with
   airflow. UAE cabin soak exceeds 65 °C; set a thermal shutdown.

## 7. After any camera connector is disturbed

Tesla service requires camera calibration to be cleared when a camera or
its position changes:

`Controls > Service > Camera Calibration > Clear Calibration`

A connector unplug/replug at the computer can also trigger a camera fault.
If a camera view stays black, restore the factory plug with **no** tap and
confirm the Tesla view returns before continuing.
