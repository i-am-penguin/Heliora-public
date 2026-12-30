# Red lights

sunnypilot has no red light detector and no red light training. It lets comma's driving model brake, and Heliora ships
the same model file (Scarab, `driving_supercombo.onnx`, sha256 `586696c9…`). Heliora does the same: the model brakes for
lights and signs that only the camera sees, Tesla's light data can add braking, and `lightd` never brakes.

## If a detector is trained later

Start from [lightd-v4](https://huggingface.co/Sculptor-AI/lightd-v4) (CC BY-NC-SA 4.0), a traffic light detector made for
the comma four road camera, not from the speed sign networks in `lightd`.

| Source | Use | Licence |
|---|---|---|
| [LISA](https://www.kaggle.com/datasets/mbornoe/lisa-traffic-light-dataset) | labelled lights, day and night | CC BY-NC-SA 4.0 |
| [Bosch Small Traffic Lights](https://github.com/bosch-ros-pkg/bstld) | small and far lights | non-commercial only |
| [S2TLD](https://huggingface.co/datasets/yangxue/S2TLD) | labelled lights | MIT |
| [comma10k](https://github.com/commaai/comma10k) | real comma frames, no light labels | MIT |

1. Label comma10k and own drives with lightd-v4's teacher or an open detector (Grounding DINO, OWLv2, RT-DETR, D-FINE).
   These are models, not data: they draw boxes, and a person has to check colour and arrows. Check each model's licence first.
2. Add frames without lights, tail lights, street lights and UAE signals as negatives and positives. Keep whole drives apart for testing.
3. Measure false reds per minute while moving, and reds found before the comfortable braking distance, on whole drives.
4. Time it on the comma four next to the driving model. `onnxruntime` is not among openpilot's dependencies, so a release has to bring it, for the CPU.
5. Colour is not enough to brake: a red arrow for another lane is also a red light. Until the detector knows the lane, use it only for alerts.
