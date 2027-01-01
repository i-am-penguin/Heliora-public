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

Twelve roads, 13 s each, started on the human driver's line and 1.5 m to the left of it. Distances are to the human
driver's line (median of the second half of the drive), right is positive.

| Road, start | Before | After |
| --- | --- | --- |
| a3e09a66, on the line | -1.49 m | -1.02 m |
| de56b100, on the line | -0.71 m | -0.31 m |
| a3e09a66, 1.5 m left | -2.02 m | -1.41 m |
| bf360aeb, 1.5 m left | -0.76 m | -0.52 m |
| The other roads | no change above 0.2 m | |

So it reduces the drift and doesn't remove it. Where it does nothing there are mostly parked cars on both sides, or the
edges aren't seen steadily. On the three one-way roads it never moved. The smallest gap to a parked car or an edge got
up to 0.2 m smaller, next to a junction where the simulated car leaves the recorded route anyway.

Simulator (`python -m tools.heliora_sim.keep_right_sim --n 40`), 5 to 16 m/s, two-way roads 6 to 10 m wide:

| | Moves over | Smallest gap on the right |
| --- | --- | --- |
| Two-way road | 35 of 40 | 1.55 m |
| Parked cars | 40 of 40 | 0.62 m |
| Oncoming cars | 36 of 40 | 1.52 m |
| Side streets | 35 of 40 | 1.55 m |
| One-way lane, open area, junction, marked road | 0 of 160 | |

Without keep-right the simulated car never moves over. In the simulator the driving model is made blind to parked cars.

## Limits

- It sees edges up to 36 m ahead and does nothing above 60 km/h. The faster the car, the more room it keeps to the right edge.
- Night, sand on the road and UAE streets are not tested. The recorded roads are in the US, by day.
- How long the model takes on the comma is not measured yet.
