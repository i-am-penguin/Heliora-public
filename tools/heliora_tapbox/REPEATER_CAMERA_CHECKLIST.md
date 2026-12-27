# Used HW4 repeater camera verification checklist

Budget: about **$50–$80** for a used HW4 side-repeater assembly.
Do this **before** buying a deserializer board. Nothing here is purchased
by this repository change.

Goal: identify the camera serializer, PoC voltage, connector, and whether
a TI FPD-Link deserializer can lock.

## A. Buy the right part

- [ ] Left assembly part family **1820734** or right **1820735**.
- [ ] Juniper / 2024+ HW4 revisions seen in the wild: `-00-C`, `-00-D`,
      `-00-E`, `-00-G`, `-00-H`. Match the label on **your** car if possible.
- [ ] Listing photos show the HW4 housing (smaller rear, red-tinted lens),
      not the HW3 part `1495865`.
- [ ] Ask the seller for a photo of the camera connector. SOP5 repeater
      camera connector is blue FAKRA C-code Tesla `1815179-02-A` /
      AMP `2307383-3`.
- [ ] Confirm the camera module itself is included, not only the empty lamp.

Used listings observed Dec 2026: roughly $71–$100 for `-00-C/-D`, higher
for later `-00-E/-G` units. Stay inside the $50–$80 target if a `-00-C/-D`
unit is electrically the same generation as the car.

## B. Visual inspection (no power)

- [ ] Photograph the housing label: part number, **16 V / 0.9 W** (HW4) vs
      **12 V / 2.2 W** (HW3).
- [ ] Photograph the coax connector keying and colour.
- [ ] Open the camera module only if the seller unit is already a donor.
      Photograph every IC top marking.
- [ ] Serializer candidates:
      - `UB971` / `DS90UB971` → FPD-Link IV, pair with **DS90UB9702**
      - `UB953` / `UB953A` → FPD-Link III, pair with **DS90UB960/962** or 9702
      - `MAX96717` / `MAX96717F` → GMSL2, **stop** (wrong deserializer family)
- [ ] Sensor candidates: Sony IMX963 (current HW4) or IMX00N (firmware
      string seen Dec 2025; possible on late-2026 builds).
- [ ] Record die markings, date codes, and PCB revision in a note.

## C. Bench power (current-limited)

Use a bench supply, **not** the car.

- [ ] Set **16.0 V**, current limit **150 mA**. HW4 repeater is ~0.9 W, so
      ~60 mA at 16 V is the expected ballpark.
- [ ] Build a PoC injector: 50 Ω coax, bias-tee or series inductor on the
      DC leg, AC-coupling capacitor toward the deserializer. Follow TI
      SNLA272 PoC guidelines.
- [ ] Confirm the camera draws current and does not exceed the limit.
- [ ] If current is ~0 or pegs the limit, stop and re-check polarity and
      connector pinout (centre = signal+PoC, shield = ground).

## D. Deserializer lock (bench host)

Requires a DS90UB9702 board (covers FPD-Link III and IV) **or** a 960 board
if the marking is already known to be UB953.

- [ ] Deserializer PoC injector **on** for bench only.
- [ ] `python3 -c` bring-up or `i2cdetect` shows the deserializer at `0x3d`.
- [ ] Initialize with `TapMode.BENCH_HOST` so I2C pass-through is enabled.
- [ ] Read RX_PORT_STS1: LOCK bit set.
- [ ] Read SER_ID and map with `identify_serializer()`.
- [ ] If LOCK fails on 9702 with cdr-mode FPD-Link IV, retry FPD-Link III
      (and the reverse).
- [ ] Capture one frame from `/dev/video*` if the Jetson driver is loaded.
      Native size should be near **2896×1876** or **2880×1876**.

## E. Optional line-rate check

- [ ] ≥8 GHz scope or TI ALP: measure forward-channel rate.
      - ~4.16 Gbps → FPD-Link III
      - ~7.55 Gbps → FPD-Link IV
      - ~6 Gbps → suspect GMSL2 (unexpected)

## F. Decision gate

| Observation | Next hardware buy |
|---|---|
| UB971 + 7.55 Gbps lock on 9702 | DS90UB9702 carrier (Leopard FP4A class or TI 9702 EVM + CSI adapter) |
| UB953 + 4.16 Gbps lock on 960 or 9702 | DS90UB960 EVM or Connect Tech JCB006 (FPD-Link III only) |
| MAX96717 | Stop. Do not buy TI FPD-Link boards. |
| No lock, unknown marking | Do not buy an 8-camera kit. Re-check PoC and coax. |

## G. What this test does **not** prove

- In-car passive/directional tap lock while Tesla remains the PoC master.
- MATE-AX tap fixture fit on **your** computer revision.
- IMX00N vs IMX963 on a 2026 China-built Juniper.
- UAE thermal behaviour.

Those stay open until a one-camera in-car trial with Tesla camera views
still healthy.
