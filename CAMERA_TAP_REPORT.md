# Heliora HW4 camera-tap report

Vehicle context: personal 2026 Tesla Model Y Juniper, China-built, HW4, UAE,
comma four. Branch `feature/multicam` already has the tap-box wire protocol,
8-camera config, comma receiver, calibration, side-vehicle tracking, and
fusion. This report resolves the **hardware integration** as far as public
sources and code allow.

**Nothing was purchased.** In-car lock is still unverified.

Confidence scale: **High** = Tesla service docs or multiple primary sources;
**Medium** = credible teardown/firmware but not a die photo of *this* VIN;
**Low** = inference or secondary blogs.

---

## 1. Hardware identification

### 1.1 Camera serializer

| Item | Finding | Confidence | Sources |
|---|---|---|---|
| Family | TI FPD-Link serializer on the camera, TI deserializer on HW4. Not GMSL2. | **High** for TI on the computer; **Medium** for the camera-side part number | [Behind the Chip HW4](https://behindthechip.substack.com/p/teslas-hw4) (TI supplies the camera video interface); HW3 cameras used TI serializers ([TMC fender-camera thread](https://teslamotorsclub.com/tmc/threads/tesla-fender-camera-output.301521/), DS90UB913A); HW3 computer used DS90UB960/954 ([Nuaxi Model Y teardown](https://nuaxi.com/en/teardown/model-y)) |
| HW4 computer deserializer | Quad TI hub, three sites, two populated on some boards. TFF wiki reads the marking as `DS90UB3702-Q1`. No TI part `DS90UB3702` exists; the matching TI FPD-Link IV quad hub is **`DS90UB9702-Q1`**. Treat `3702` as a probable misread of `9702`. | **Medium** | [TFF HW4 wiki](https://tff-forum.de/t/wiki-hardware-informationen-hw4/381890); [TI DS90UB9702-Q1](https://www.ti.com/product/DS90UB9702-Q1); [greentheonly HW4 teardown](https://threadreaderapp.com/scrolly/1625905179282354194) (12 camera connectors, 3× quad deserializers) |
| Camera serializer PN | **Not publicly photographed** on an HW4 camera PCB. Leading candidate: **DS90UB971-Q1** (pairs with 9702). Fallback: **DS90UB953-Q1** if Tesla kept FPD-Link III cameras and only upgraded the computer (9702 is backward compatible with 953). | **Low–Medium** | TI 9702 datasheet lists 971 and 953 as supported serializers; no public HW4 camera die photo found |
| GMSL2 / MAX96712 | Early 2023 cost blogs guessed Maxim. Later board photos and the TFF wiki identify TI. | **Low** (superseded) | [elecfans 2023 guess](https://www.elecfans.com/d/2021007.html) vs TFF wiki |

**Mandatory gate:** open one used HW4 repeater and read the serializer marking
(`REPEATER_CAMERA_CHECKLIST.md`).

### 1.2 Link rate

| Item | Finding | Confidence | Sources |
|---|---|---|---|
| If UB971 + 9702 | **7.55 Gbps** forward, ~47–52 Mbps backchannel, coax or STP, PoC | **High** for the TI parts; **Medium** that Tesla runs them at that rate | [DS90UB9702-Q1 datasheet](https://www.ti.com/lit/ds/symlink/ds90ub9702-q1.pdf); [DS90UB971-Q1EVM](https://www.ti.com/tool/DS90UB971-Q1EVM) |
| If UB953 + 960/9702 | **4.16 Gbps** FPD-Link III | **High** for the TI parts | [TI SNLA272](https://www.ti.com/lit/an/snla272/snla272.pdf) |
| Payload fit | 2896×1876×12 bit×36 fps ≈ **2.35 Gbps** raw. Fits 4.16 Gbps with CSI-2/line overhead. 7.55 Gbps is not *required* by pixel rate alone. | **Medium** | Resolution sources below |

### 1.3 Connector type

HW4 is **not** “all FAKRA” and **not** H-MTD.

| Location | Finding | Confidence | Sources |
|---|---|---|---|
| Car computer (HW4) | **TE MATE-AX** mini-coax, 2- and 4-position, 90° housings. SOP5 LHD: X870 white 2-pos, X838 black 4-pos, X891 blue 2-pos. Fascia (SOP7 LHD): X892 bordeaux 2-pos AMP 2-2450841-4. | **High** | [X870 SOP5](https://service.tesla.com/docs/ModelY/ElectricalReference/prog-201/connector/x870/), [X838 SOP5](https://service.tesla.com/docs/ModelY/ElectricalReference/prog-201/connector/x838/), [X891 SOP5](https://service.tesla.com/docs/ModelY/ElectricalReference/prog-201/connector/x891/), [X892 SOP7](https://service.tesla.com/docs/ModelY/ElectricalReference/prog-217/connector/x892/), [TE MATE-AX](https://www.te.com/en/product-2357600-1.html) |
| Repeater camera | **FAKRA C-code** (signal blue), TE AMP 2307383-3, Tesla 1815179-02-A, 0–6 GHz | **High** | [X823 SOP5](https://service.tesla.com/docs/ModelY/ElectricalReference/prog-201/connector/x823/), [TE 2307383-3](https://www.te.com/en/product-2307383-3.html) |
| Fascia camera | **FAKRA E-code** green AMP 2307383-5, Tesla 1815179-04-A | **High** | [X895 SOP7](https://service.tesla.com/docs/ModelY/ElectricalReference/prog-217/connector/x895/) |
| Windshield / some pillars | **Rosenberger FAKRA** (59K27D / 59Z143 families) still used on SOP5 | **High** | [X896](https://service.tesla.com/docs/ModelY/ElectricalReference/prog-201/connector/x896/), [X898](https://service.tesla.com/docs/ModelY/ElectricalReference/prog-201/connector/x898/), [X816](https://service.tesla.com/docs/ModelY/ElectricalReference/prog-201/connector/x816/) |
| Inline joints | TE FAKRA C-code male AMP 2359320-3 (X885M, X822M) | **High** | [X885M SOP5](https://service.tesla.com/docs/ModelY/ElectricalReference/prog-201/connector/x885m/) |
| H-MTD | Not used on these Tesla camera circuits | **High** | Same connector reference |

A tap fixture needs **MATE-AX jumpers at the computer** and matching camera-side
FAKRA/Rosenberger gender/keying. Classic FAKRA-only Y-cables will not mate
with X870/X838/X891.

### 1.4 Coax pinout

Every exterior camera circuit in the SOP5/SOP7 reference is **one cavity**:
function `Coax`, wire black **D302**, center conductor = signal + PoC,
shield = ground. No separate power pin.

| Confidence | **High** | Sources: X823, X824, X817, X838, X870, X896, X898 |

### 1.5 Power-over-coax voltage

| Item | Finding | Confidence | Sources |
|---|---|---|---|
| HW4 repeater marking | **16 V / 0.9 W** (HW3 was 12 V / 2.2 W) | **High** | [TeslaNorth HW3 vs HW4 repeater](https://teslanorth.com/2023/06/18/tesla-side-repeater-hw3-vs-hw4/), [TMC FSD v13 thread](https://teslamotorsclub.com/tmc/threads/fsd-v13-x.335269/page-181) |
| Vehicle LV rail | Juniper: 16 V Li-ion 6.9 Ah (≈15.5 V operating) **or** 14.4 V 12 Ah pack | **High** | [Tesla Model Y service manual Electrical](https://service.tesla.com/docs/ModelY/ServiceManual/en-us/GUID-8CBDB47F-0D3A-4827-AB98-982A92234D79.html) |
| Other cameras | Same 16 V class expected; not individually photographed | **Medium** | Repeater marking + shared HW4 PoC architecture |

The tap-box must **not** inject PoC onto a live Tesla coax.

### 1.6 Sensor model and resolution

| Item | Finding | Confidence | Sources |
|---|---|---|---|
| Sensor | Sony **IMX963** (custom IMX490-class) on HW4 exterior cameras | **High** for 2023–2025 HW4; **Medium** for a late-2026 China Juniper | [greentheonly / Not a Tesla App IMX963](https://www.notateslaapp.com/news/3381/tesla-may-be-upgrading-fsd-cameras-soon); [Yole HW4 repeater teardown](https://www.yolegroup.com/yole-group-actuality/teslas-module-teardowns-from-our-automotive-track/) (Sony CIS, not onsemi) |
| Successor | Firmware string **IMX00N** appeared Dec 2025 | **Medium** that some new cars may ship it; **Low** that *this* UAE 2026 car has it | [Electrek 2025-12-02](https://electrek.co/2025/12/02/tesla-new-camera-upgrade-casting-more-doubt-full-self-driving-promises/), greentheonly |
| Native resolution | Firmware: **2880×1876**, up to 45 fps. TeslaCam / recordings: **2896×1876** front, ~36 fps. Side/rear TeslaCam files are often **1448×938** (binned). | **High** for 5 MP class; **Medium** on 2880 vs 2896 | [greentheonly Mar 2023 firmware](https://threadreaderapp.com/user/greentheonly); [TMC TeslaCam sizes](https://teslamotorsclub.com/tmc/threads/how-to-tell-if-new-car-has-hw4.295726/page-3) |
| Existing code | `cameras.py` uses 2896×1876 for all 8. Keep that until a bench capture says otherwise. | — | `tools/heliora_tapbox/cameras.py` |

FCC: Tesla camera modules are not radio transmitters. FCC ID search under
grantee `2AEIM` shows radar, UWB, TCU, chargers — **no camera-module grant**.
Ingenic T31/T41: **no public HW4 camera teardown** places an Ingenic SoC in
these modules. HW3 cameras were sensor + serializer only.

### 1.7 Frame format per camera

| Camera | On-wire format (inferred) | TeslaCam recording | Confidence |
|---|---|---|---|
| All 8 exterior | MIPI CSI-2 **RAW12** Bayer from IMX963, serialized over FPD-Link. CFA reported as RGGB by some blogs and RCCB/custom by others — **unresolved**. | Front: 2896×1876 ~36 fps. Sides/rear often 1448×938. | RAW12 **Medium**; CFA **Low** |
| Cabin | Separate interior camera, out of scope | — | — |

Tesla does not publish the CSI-2 datatype. Bench capture of the used repeater
is the way to confirm RAW12 vs RAW10 and the active raster.

### 1.8 Per-camera connector map (LHD)

See `tools/heliora_tapbox/WIRING_GUIDE.md` for the full table. Short form:

| Camera | Camera / inline | Computer (LHD) |
|---|---|---|
| Repeater L/R | X823 / X824 | X870 cav 2 / 1 |
| Pillar L/R | X816 → X822; X817 | X838 cav 1 / 4 |
| Front main | X898 → X885 | X838 cav 2 |
| Rear | X866 | X838 cav 3 |
| Front wide | X896 → X886 | X891 cav 2 |
| Front fascia | X895 → X887 | X892 cav 1 (SOP7+) |

---

## 2. Buyable hardware (do not purchase yet)

Prices are public list/street figures as of Dec 2026 and will move.

### 2.1 Decision order

1. Used HW4 repeater (~$50–$80) — **first**.
2. One deserializer that matches the marking.
3. Jetson + tap fixtures for **four side cameras**.
4. Second deserializer only after the first four lock in-car.

### 2.2 Deserializer boards

| Role | Part | Why | Public price | Link |
|---|---|---|---|---|
| **Primary if UB971 / unknown** | TI **DS90UB9702-Q1EVM** | Quad FPD-Link IV, also accepts FPD-Link III; CSI-2 out; CMLOUT replicate ports | TI “Request” — **no public cart price** | [ti.com/tool/DS90UB9702-Q1EVM](https://www.ti.com/tool/DS90UB9702-Q1EVM) |
| Chip only | DS90UB9702TRURTQ1 | For a custom carrier | ~$39 qty 1 Mouser | [Findchips](https://www.findchips.com/search/DS90UB9702TRURTQ1) |
| Integrated 8-cam box | Leopard **LI-AGO-BOX-FP4A** | AGX Orin + TI 9702, 2× 4-in-1 FAKRA, PoC, FAKRA-Z | **$3249** | [leopardimaging.com](https://leopardimaging.com/product/platform-partners/nvidia/agx-orin-cammera-kits/li-ago-box-fp4a) |
| Same box, 9724 | Leopard **LI-AGO-BOX-FP4B** | Alternate FPD-Link IV deserializer | **$3249** | [FP4B](https://leopardimaging.com/product/platform-partners/nvidia/agx-orin-cammera-kits/li-ago-box-fp4b/) |
| Fallback if UB953 | TI **DS90UB960-Q1EVM** | Quad FPD-Link III, 4.16 Gbps | ~$582–$659 | [Octopart](https://octopart.com/ds90ub960-q1evm-texas+instruments-89700454), [Mouser listing](https://www.findchips.com/detail/DS90UB960-Q1EVM/Texas-Instruments) |
| Fallback Jetson FPD-Link III | Connect Tech **JCB006** + Rogue AGX202 | 8× FPD-Link III, **MATE-AX** inputs, PoC 12 V | ~AUD $597–$628 board only; needs Rogue + AGX Orin | [connecttech.com JCB006](https://connecttech.com/product/fpd-link-iii-camera-board-2/) |
| Fallback AGX | D3 **16× FPD-Link III** card | 16 channels, AGX Orin/Xavier | **$799** | [d3embedded.com](https://www.d3embedded.com/product/designcore-nvidia-jetson-agx-orin-fpd-link-iii-interface-card/) |
| Not a deserializer | Leopard LI-JXAV-MIPI-ADPT-4CAM | MIPI adapter, **not** FPD-Link | $169 | [Leopard](https://leopardimaging.com/product/accessories/adapters-carrier-boards/for-nvidia-jetson/li-jxav-mipi-adpt-4cam/) |

**Recommendation:** after the repeater ID, prefer a **DS90UB9702** path. It
covers both 971 and 953. Do **not** buy JCB006 / D3 FPD-Link III cards unless
the camera is confirmed UB953 **and** the link is 4.16 Gbps. Those boards
also source 12 V PoC — disable PoC before any in-car connection.

The 9702 EVM CSI connector is not a Jetson 22-pin flex. Budget a CSI adapter
or use the Leopard box if a turnkey AGX system is acceptable.

### 2.3 Splitter / tap cables

| Part | Role | Public price | Link |
|---|---|---|---|
| Mini-Circuits **ZADC-10-63-S+** | 2.5–6 GHz directional coupler, SMA, ~11.7 dB | **$65.71** | [Mini-Circuits](https://www.minicircuits.com/WebStore/modelSearch.html?model=ZADC-10-63-S%2B) |
| Mini-Circuits **ZHDC-10-63-S+** | 50 MHz–6 GHz coupler | **$366.33** | [Mini-Circuits](https://www.minicircuits.com/WebStore/dashboard.html?model=ZHDC-10-63-S%2B) |
| Connect Tech **CBG341** | MATE-AX to 4× FAKRA, 1 m | quote | JCB006 manual |
| TE MATE-AX housings 2357600 / 2450841 + terminals 2350600-1 | Computer-side jumpers | distributor | [TE 2357600](https://www.te.com/en/product-2357600-1.html) |
| TE FAKRA 2307383-3 / 2359320-3 | Repeater / inline FAKRA | distributor | TE product pages |

ZADC-10-63-S+ covers 6 GHz, which is enough for 4.16 Gbps and marginal for
7.55 Gbps (Nyquist ~3.8 GHz plus harmonics). It is SMA, not MATE-AX. A
finished automotive tap still needs a 50 Ω fixture with DC-pass through and
AC-coupled tap. **A passive T or Y is not acceptable.**

### 2.4 Jetson

| Part | Role | Public price | Link |
|---|---|---|---|
| **Orin Nano Super Dev Kit** 945-13766-0000-000 | 4-camera bring-up | **$399** (was $249) | [B&H](https://www.bhphotovideo.com/c/product/1994308-REG/nvidia_945137660000000_jetson_orin_nano_super.html), [NVIDIA FAQ](https://developer.nvidia.com/embedded/faq) |
| **Orin NX 16GB module** 900-13767-0000-001 | 8-camera + TensorRT | **$999** 1KU+ list | [Arrow](https://www.arrow.com/en/products/900-13767-0000-001/nvidia.html) |
| AGX Orin Dev Kit | Needed for D3 / some Leopard carriers | **$3499** | NVIDIA FAQ |

Orin Nano Super CSI: **J21 is the only 4-lane connector**; J20 is 2-lane.
One quad deserializer aggregated onto one 4-lane CSI port belongs on **J21**.
Eight cameras need two CSI ports → Orin NX / AGX or the Leopard AGX box.

CSI bandwidth check: 4× 2896×1876×12×36 ≈ 9.4 Gbps raw. One 4-lane D-PHY
port at 2.5 Gbps/lane is 10 Gbps — tight. Downscale on the Jetson after
capture; do not try to stream native RAW over USB Ethernet.

### 2.5 Rough 4-camera kit (after serializer ID)

| Item | Estimate |
|---|---|
| Used repeater | $50–$80 |
| 9702 EVM or equivalent carrier | unknown–$400+ (EVM quote) |
| Orin Nano Super | $399 |
| 4× coupler + MATE-AX/FAKRA jumpers | $250–$400 |
| 9–20 V automotive DC-DC, fuse, enclosure | $110–$170 |
| **Total** | **~$900–$1,500** plus EVM quote |

Spending still requires explicit owner approval.

---

## 3. Software written on this branch

| Path | Purpose |
|---|---|
| `tools/heliora_tapbox/deserializer.py` | UB960/9702 init, RX-only vs bench I2C pass-through |
| `tools/heliora_tapbox/mock_deserializer.py` | CI mock chip + frame sources |
| `tools/heliora_tapbox/i2c_backend.py` | Linux `/dev/i2c-N` backend |
| `tools/heliora_tapbox/jetson_capture.py` | Capture-to-HMC1 bridge |
| `tools/heliora_tapbox/jetson/*.dts` | Tegra234 overlays for 9702 and 960 |
| `tools/heliora_tapbox/jetson/v4l2_argus.yaml` | V4L2 config; Argus is the wrong API for this SerDes |
| `tools/heliora_tapbox/tests/test_deserializer.py` | Mock harness tests |
| `tools/heliora_tapbox/WIRING_GUIDE.md` | Juniper install |
| `tools/heliora_tapbox/REPEATER_CAMERA_CHECKLIST.md` | $50–$80 camera test |

In-car default: **backchannel TX off, I2C pass-through off, PoC off**.
Bench default for the used camera: pass-through on, serializer ID readable.

JetPack does not ship `ds90ub960`. The overlay is ready; the kernel driver
still has to be ported onto L4T.

CI:

```bash
PYTHONPATH=. python3 -m pytest tools/heliora_tapbox/tests/test_deserializer.py \
    openpilot/system/heliora_multicam/tests/test_multicam.py -q
```

---

## 4. Wiring, power, verification

- Install guide: `tools/heliora_tapbox/WIRING_GUIDE.md`
- Repeater checklist: `tools/heliora_tapbox/REPEATER_CAMERA_CHECKLIST.md`

Safe tap: unplug at the computer, insert a matched MATE-AX jumper through a
DC-pass / AC-tap fixture, keep Tesla as the only PoC and I2C master.

Power: fused accessory feed, 9–20 V DC-DC, ignition timer. Measure whether
the car has the 16 V or 14.4 V LV pack.

---

## 5. Open roadblocks

1. **Camera serializer marking** — still unread on a public HW4 camera PCB.
2. **In-car RX-only lock** — TI says FPD-Link lock does not *require* the
   backchannel ([E2E](https://e2e.ti.com/support/interface-group/interface/f/interface-forum/1002073/ds90ub926qsevb-ds90ub926qsevb---lock-problem-with-optical-link)),
   but TI also says these parts were not designed as passive taps. Unverified.
3. **MATE-AX tap fixture** — no off-the-shelf Tesla MATE-AX directional
   coupler was found.
4. **IMX00N** on late-2026 Shanghai builds — check the used camera and the
   car’s camera labels.
5. **L4T driver port** for `ds90ub960` / `ds90ub9702`.
6. **FAKRA 6 GHz rating** vs 7.55 Gbps FPD-Link IV — TE lists repeater FAKRA
   at 0–6 GHz. If the link is 7.55 Gbps, confirm eye margin on the tap.

Until (1) and (2) are done on the bench and then on **one** repeater in the
car, do not buy an 8-camera kit.
