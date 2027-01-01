# Keeping right on roads without lane markings

On a road without lane markings the driving model keeps whatever sideways position it happens to have. Heliora measures
the free road from the camera, from kerb to kerb or to the parked cars, and moves the car over to where people drive.

| Part | Where |
| --- | --- |
| Road model and edge finder | `openpilot/selfdrive/heliora/road_vision.py` |
| Process that runs it twice a second | `openpilot/selfdrive/heliora/roadd.py` |
| Steering | `openpilot/selfdrive/controls/lib/keep_right.py` |
| Switch | Settings, "Keep Right Without Lane Lines" (`HelioraKeepRight`, on by default) |
| Simulator | `tools/heliora_sim/keep_right_sim.py` |
| Recorded roads | `tools/heliora_road/replay_av2.py` |

## What it does

- Two-way road: keeps about 2.2 m from the car's center to the right edge on a 6 m road and 2.6 m on an 8 m road. That is
  what the human drivers of the recorded roads do.
- Road with room for one car: only comes back when it is left of the middle.
- Parked cars: they count as the edge. If one leaves too little room after it has moved over, it moves back to the left.
- Junctions, open areas, one side not seen, lane lines seen, turns, a car in the right blind spot: it does nothing.

It adds at most 0.3 m/s² sideways, and 1.0 m/s² to make room for a parked car. The steering limits stay as they are.

## The model

PIDNet-S, trained on Cityscapes, MIT licence (`models/LICENSE.PIDNet`). `export.py` turns the ONNX file that Qualcomm
publishes into a 384x128 picture that starts just above the horizon: 1.15 billion multiplications per look. A 640x256
picture finds a kerb at 20 m more often (48% within 0.5 m, against 33%), but costs 3.8 billion.

It runs on the comma's main processor through `openpilot/selfdrive/heliora/vision_runtime.py`, which makes it wait when the
driving model or the planner is short of time. Without that file the process reports that it is unavailable and the car
drives as before.

## Results

Recorded unmarked roads: Argoverse 2 (CC BY-NC-SA, not included here). The recorded pictures are shifted to where the
simulated car is, and the driving model and keep-right steer it, with two looks a second and 0.5 s of delay.

RESULTS

## Limits

- It sees edges up to 36 m ahead and starts no move above 45 km/h. Above that there is no time to make room for a parked car.
- Night, sand on the road and UAE streets are not tested. The recorded roads are in the US, by day.
- How long the model takes on the comma is not measured yet.
