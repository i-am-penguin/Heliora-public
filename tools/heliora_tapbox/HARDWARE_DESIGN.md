# Heliora Live Tesla HW4 Multi-Camera Tap-Box — Hardware Design & BOM

## 1. Safety Principle (Non-Negotiable)
The tap-box is **strictly RX-only and DC-isolated** from Tesla's Autopilot / AEB camera bus:
- **Zero TX / Zero Backchannel**: The deserializer backchannel transmitter and I2C pass-through **must be disabled in hardware/register init** (RX snooping only).
- **DC-Blocked Power-over-Coax (PoC)**: Passive RF directional couplers include series DC-blocking capacitors on the coupled tap port so Tesla's HW4 computer continues supplying PoC power and bidirectional control channel to every camera with <0.6 dB insertion loss.
- **100% Reversible Plug-and-Play**: Uses OEM-matched 50 Ohm FAKRA Z / Water-Blue Y-coupler harnesses behind the glovebox HW4 computer — unplugging restores stock factory wiring in 2 minutes.
- **Never modifies Tesla AEB, Autopilot HW4, or comma panda safety limits.**

---

## 2. Tesla HW4 Camera & SerDes Analysis (With Sources)

### Camera Configuration (2026 Tesla Model Y Juniper, HW4)
- **8 exterior cameras**: 2x windshield (`front_main`, `front_wide`), 2x B-pillar (`pillar_left`, `pillar_right`), 2x front-fender repeaters (`repeater_left`, `repeater_right`), 1x rear (`rear`), 1x front bumper (`front_bumper`).
- **Image sensor**: Sony **IMX963** (5.43 MP, 2896x1876, 12-bit RAW, ~36 fps). Raw pixel bandwidth ~ `2896 x 1876 x 12 x 36 = 2.35 Gbps` (~2.9-3.1 Gbps on wire with 8b/10b + CSI-2 overhead).

### SerDes Chip Status (Confirmed vs. Likely)
| Generation | Confirmed / Likely SerDes | Link Standard | Evidence / Sources |
|---|---|---|---|
| **HW3 (AP3.0)** | **Confirmed**: TI `DS90UB960-Q1` (quad 4.16 Gbps deserializer) + `DS90UB954-Q1` (dual deserializer) paired with `DS90UB953-Q1` camera serializers | TI FPD-Link III (4.16 Gbps, 50 Ohm FAKRA coax + PoC) | [Nuaxi Model Y Chip Teardown](https://nuaxi.com/en/teardown/model-y) (`DS90UB960WRTDRQ1`, `DS90UB954TRGZRQ1`), [EEWorld AP3.0 Domain Controller Analysis](https://en.eeworld.com.cn/news/qcdz/eic495216.html) |
| **HW4 (AI4, Model Y Juniper)** | **Exact part # unconfirmed in public teardowns**; TI confirmed as camera video interface vendor. **Leading candidates**: (1) **TI `DS90UB9702-Q1`** (FPD-Link IV quad 7.55 Gbps deserializer, paired with `DS90UB971-Q1`; backwards-compatible with FPD-Link III and includes 4x CMLOUT replicated outputs), OR (2) **TI `DS90UB960-Q1` / `DS90UB962-Q1`** (FPD-Link III quad 4.16 Gbps, which still fits IMX963 2.35 Gbps payload). | TI FPD-Link IV (7.55 Gbps) or FPD-Link III (4.16 Gbps) over 50 Ohm FAKRA coax + PoC | [Behind the Chip: Tesla's HW4](https://behindthechip.substack.com/p/teslas-hw4) (confirms TI supplies camera video interface on HW4 + 5 MP cameras), [TechInsights HW4.0 1960600 Teardown](https://www.techinsights.com/blog/deep-dive-teardown-tesla-fsd-computer-hw40-1960600-automotive), [greentheonly Model Y HW4 Board Teardown](https://x.com/greentheonly/status/1686146094160359424) / [TeslaNorth](https://teslanorth.com/2023/07/12/tesla-model-y-hardware-4-teardown/), [TI DS90UB9702-Q1 Datasheet](https://www.ti.com/product/DS90UB9702-Q1) |

### Mandatory Pre-Order Verification Step (1 Hour, ~$50)
Before purchasing the deserializer capture boards, confirm the exact serializer IC inside the Juniper HW4 camera:
1. Buy one used HW4 repeater camera (~$50-$80) and inspect the serializer IC package marking (`UB971` -> FPD-Link IV `DS90UB9702-Q1`; `UB953` -> FPD-Link III `DS90UB960-Q1`; `MAX96717` -> ADI GMSL2 `MAX96712`/`MAX96724`), **OR**
2. Probe one HW4 FAKRA coax line with a >=10 GHz oscilloscope / TI ALP USB2ANY to measure forward line rate (4.16 Gbps vs 7.55 Gbps vs 6 Gbps GMSL2).

---

## 3. Signal Chain Architecture

```
Tesla HW4 Camera (IMX963 + Ser)
   |  50 Ohm FAKRA Coax (PoC + Forward Video + Backchannel)
   v
[Passive RF Directional Coupler (-10 to -15 dB tap, DC-blocked)]
   +--> Straight-through (<0.6 dB loss, PoC intact) --> Tesla HW4 Computer (untouched)
   +--> Coupled RX-only tap (AC-coupled, no TX)     --> Deserializer Carrier (1-2x Quad TI DS90UB9702-Q1 or DS90UB960-Q1)
                                                             |  MIPI CSI-2 (4-lane x 2 or 4 ports)
                                                             v
                                                    Jetson Orin NX 16GB (or Orin Nano Super 8GB)
                                                      - V4L2 / NVMM capture (20 Hz)
                                                      - TensorRT FP16 RT-DETR-R18 + UFLD-v2 side perception
                                                      - HMC1 frame + HMP1 perception streaming
                                                             |  USB-C 1GbE / 2.5GbE (static 192.168.77.2 -> .1)
                                                             v
                                                    comma four (heliora_multicam daemon -> VisionIPC + cereal -> modeld)
```

---

## 4. Bill of Materials (BOM) & Rough Pricing

> **Priority recommendation**: Start with a **4-camera tap** (`repeater_left`, `repeater_right`, `pillar_left`, `pillar_right`), which delivers ~95% of live driving value (wheel-level lane centering, continuous lateral gap buffer, side-clearance gating) on a single quad deserializer + Jetson Orin Nano Super.

| Item | Candidate Part(s) | Qty | Est. Unit (USD) | Est. Total (USD) | Notes |
|---|---|---:|---:|---:|---|
| **Compute (Tap-Box)** | NVIDIA Jetson Orin Nano Super 8GB Dev Kit ($249) **or** Jetson Orin NX 16GB + carrier ($699) | 1 | $249-$699 | $249-$699 | Orin Nano Super handles 4-5 cams + TensorRT FP16 @ 20 Hz; Orin NX 16GB for all 8 cams |
| **Quad Deserializer Board** | **If FPD-Link IV**: TI `DS90UB9702-Q1EVM` or Connect Tech / Leopard Imaging FPD-Link IV Jetson CSI board. **If FPD-Link III**: TI `DS90UB960-Q1EVM` + CSI adapter or Leopard Imaging `LI-JTX1-MIPI-ADPT-4CAM`. **If GMSL2 fallback**: Leopard Imaging / Arducam MAX96712/MAX96724 Quad GMSL2 board | 1-2 | $250-$450 | $250-$900 | 1 board = 4 cameras (repeaters + pillars); 2 boards = all 8 cameras |
| **Passive RF Directional Couplers (50 Ohm, DC-blocked)** | Mini-Circuits `SYDC-16-23+` / `ADC-15-4+` (or 6 GHz wideband coupler for 7.55 Gbps FPD-Link IV) on custom 50 Ohm PCB with SMA/FAKRA + 100 nF DC-block caps | 4-8 | $25-$45 | $100-$360 | Main line passes DC (PoC); tap port is AC-coupled RX-only |
| **FAKRA Coax Y-Harness Cables** | Rosenberger 50 Ohm RTK031 FAKRA-Z (Water Blue) Male-to-Female jumpers (30 cm) | 8-16 | $10-$15 | $80-$240 | Plug-and-play reversible install behind glovebox |
| **Automotive Power Supply** | 9-20V Wide-Input -> 19V/5V Buck-Boost with IGN-sense & 30 s shutdown timer (e.g. Mini-Box DCDC-USB-200) | 1 | $60-$90 | $60-$90 | **Important**: 2026 Model Y Juniper LV Li-ion rail runs ~15.5V nominal! |
| **USB-C Ethernet Link** | USB-C to 2.5GbE (RTL8156B) or 1GbE (AX88179) adapter x2 + shielded Cat6A patch cable (0.5 m) | 2 | $15-$25 | $35-$55 | Dedicated point-to-point subnet `192.168.77.0/24` (<0.5 ms RTT) |
| **Enclosure & Thermal** | Aluminum heatsink case, automotive thermal pads, LV fuse tap, passenger footwell mount | 1 | $50-$80 | $50-$80 | UAE summer cabin temps exceed 65 C parked; configure Jetson thermal auto-shutdown |
| **Pre-Order Verification** | Used HW4 repeater camera for serializer IC ID | 1 | $50-$80 | $50-$80 | Confirms FPD-Link IV vs III before ordering deserializer boards |
| **Estimated Total** | **4-Camera Priority Kit (Orin Nano Super)** / **8-Camera Full Kit (Orin NX 16GB)** | | | **$875-$1,150** (4-cam) / **$1,800-$2,450** (8-cam) | Spending requires explicit user approval |
