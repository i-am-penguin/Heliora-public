# Heliora

Private driving-assist software for a 2026 Tesla Model Y (HW4, UAE) running on a comma four. It is a fork of [commaai/openpilot](https://github.com/commaai/openpilot), with `opendbc` included as plain files so the repo builds on its own.

> Development software, not reviewed by comma.ai. Keep your hands on the wheel and watch the road at all times.

## What it adds

- Recognition of the 2026 Model Y steering firmware `TeMYG4_Main_0.0.0 (92),Y4OC003.11.2` ([commaai/opendbc#4219](https://github.com/commaai/opendbc/pull/4219))
- Lane keeping that works with any comma mount position, including roads with faded or missing lane lines
- Moving away gently from a car that gets too close in the next lane
- Smoother braking, collision avoidance and sudden-congestion handling
- Traffic lights, stop signs and junctions, using Tesla's own CAN signals
- Speed bump detection and UAE signs and road conventions

Tesla's own emergency braking stays on, and the panda safety limits are unchanged from stock.

## Installing

Install a prebuilt branch over SSH, following `INSTALL.md` on that branch. The newest build is listed below; earlier ones remain as fallbacks.

| Branch | Use |
|---|---|
| `cloud/final-full-v3` | Current build |
| `cloud/final-full-v2` | Previous build |
| `device` | Known-good fallback (do not edit) |

## Checks

- `scripts/car_safety_audit.sh` confirms the car-facing code is safe before any build ships.
- Every build is scored against a sealed set of blind driving scenarios that training never sees.
