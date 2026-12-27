# Public OpenSCENARIO (.xosc) Scenario Libraries — Licence Notes

`tools/heliora_sim/openscenario.py` imports standard ASAM OpenSCENARIO 1.0 / 1.1 / 1.2 (`.xosc`) files.
Drop any `.xosc` files into a folder and pass `--xosc-dir <folder>` to `sim_full.sh` or `batch_runner.py`.

## Recommended Public Scenario Libraries

| Library | Source | Licence | Notes |
|---|---|---|---|
| **CARLA ScenarioRunner** | https://github.com/carla-simulator/scenario_runner | **MIT** | NHTSA pre-crash, cut-ins, lane changes, pedestrians, construction zones, OpenSCENARIO 1.0 examples. Commercial & private use permitted with copyright notice. |
| **ASAM OpenSCENARIO Examples** | https://github.com/asam-ev/OpenSCENARIO | **Apache-2.0** | Reference OpenSCENARIO 1.1/1.2 XML scenarios (highway cut-ins, overtaking, pedestrian crossings, weather/environment actions). |
| **UN R157 ALKS Scenarios (esmini / openPASS)** | https://github.com/esmini/esmini | **MPL-2.0** (code) / **Apache-2.0** (sample scenarios) | Regulatory Automated Lane Keeping System test scenarios (cut-in, cut-out, deceleration, stationary target). |
| **MetaDrive ScenarioNet** | https://github.com/metadrive-simulator/scenarionet | **Apache-2.0** (code; dataset licences vary) | Converts Waymo Open Motion (non-commercial research), nuPlan (non-commercial research), and nuScenes into MetaDrive scenarios. Respect upstream dataset licences; do not redistribute restricted datasets. |
| **Heliora Built-in Samples** | `tools/heliora_sim/xosc_samples/` | **MIT** (Heliora) | 3 UAE-focused OpenSCENARIO 1.1 samples shipped with this repo. |
