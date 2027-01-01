# Road object detector

The model behind the `HelioraObjectDetector` option: people, cyclists, vehicles, animals and debris, seen by the road and wide cameras.
The option is **off by default**.

`openpilot/selfdrive/heliora/models/heliora_objects.onnx` is YOLOX-Nano exactly as Megvii published it. Nothing was trained for it here.
`make_model.py` makes it from their file: only the picture size changes, from 416x416 to 640x256. COCO has no class for debris, but the
network knows suitcases, bottles, balls, chairs and 50 other things that don't belong on a road. Whichever it sees there is debris.

Up to December 2026 this was a copy of the same network that had been trained here to see people far away. It saw further than 45 m
better, and needed 2.6 times the computing, so it could not look as often.

The car's code is in `openpilot/selfdrive/controls/lib/heliora_detector`. It looks at three views in turn, all 640x256:

| View | Camera | Sees | A person at 50 m |
|---|---|---|--:|
| far | road, full resolution | the middle 31 degrees | 39 px |
| near | road, reduced | the whole width, 61 degrees | 18 px |
| wide | wide | crossing traffic close by | 9 px |

What it does besides running the network:

- **An unsure look continues a sure track**, as in [ByteTrack](https://arxiv.org/abs/2110.06864). Not for vehicles.
- **Passengers are left out**: a person inside the box of a vehicle, with their feet well above its wheels.
- **Writing on the road is left out**: a vehicle less than half a meter tall. The network takes large painted letters for cars.
- **The views are put together** in `crossing_users.py`, so that two looks at one person from two views count as two.

## Results

Measured by `evaluate.py` on 26 [PandaSet](https://pandaset.org) drives, turned into what a comma four sees, 1,040 looks in each view. The
distances come from a laser scanner. It counts from a certainty of 0.55, where the planner starts to act. The scores behind that certainty
were chosen on these same drives, so expect a little worse elsewhere.

Found in one look, far view:

| | 15-30 m | 30-45 m | 45-60 m | 60-80 m | 80-100 m |
|---|--:|--:|--:|--:|--:|
| people | 75% | 82% | 59% | 36% | 5% |
| people, without continuing tracks | 68% | 73% | 46% | 24% | 4% |
| people, the network trained here | 75% | 76% | 61% | 49% | 28% |
| vehicles | 94% | 87% | 79% | 62% | 38% |
| vehicles, the network trained here | 97% | 94% | 88% | 75% | 57% |

In the near view it finds 93% of the people up to 15 m, 64% at 15-30 m and 41% at 30-45 m. Cyclists are too rare in these drives to say much:
74% of 31 at 15-30 m, 22% of 18 at 30-45 m, none of 35 beyond 60 m.

Error of one look, as if the camera were at the comma's height (distance: middle ± spread; to the side: spread):

| | 0-15 m | 15-30 m | 30-45 m | 45-60 m | 60-80 m |
|---|--:|--:|--:|--:|--:|
| people, distance | -3 ± 5% | -5 ± 8% | +6 ± 9% | +7 ± 20% | +5 ± 21% |
| people, to the side | 0.3 m | 0.4 m | 0.8 m | 1.8 m | 2.1 m |
| vehicles, distance | +4 ± 12% | +4 ± 12% | +4 ± 11% | +5 ± 18% | -3 ± 15% |
| vehicles, to the side | 0.3 m | 0.3 m | 0.4 m | 0.6 m | 0.9 m |

Boxes on nothing per 1,000 looks in the far view: people 102, cyclists 26, vehicles 19, debris 6. In the near view: people 29, cyclists 27,
vehicles 158, debris 18. One vehicle in each view was in our path, none of the others were.

Animals and debris don't occur in those drives, so they were measured in photos, shown at several heights. Half a meter is 19 px at 30 m in the
far view. The animals are from the validation part of COCO, which has no camels. The debris is real, on real roads.

| | 10 px | 16 px | 24 px | 40 px | 80 px |
|---|--:|--:|--:|--:|--:|
| animals | 0% | 6% | 20% | 54% | 79% |
| debris | 1% | 12% | 41% | 77% | 83% |

Not measured: camels, heat haze, sand, and anything on the car itself.

## Measure it again

```bash
uv pip install onnxruntime opencv-python-headless pandas requests remotezip
export PYTHONPATH=$PWD
python tools/heliora_object_det/prepare_data.py --out ~/objdet/data
python tools/heliora_object_det/evaluate.py --data ~/objdet/data
```

Another model reports other scores for the same certainty. `SURE_SCORE` in `yolox.py` has the score of each kind from which the planner
acts. Set it again from the boxes on nothing that `evaluate.py` prints.

## On the comma

The detector runs on the processor, not on the GPU, through `openpilot/selfdrive/heliora/vision_runtime.py`: the driving model and
driver monitoring already fill the GPU. It wants 10 looks a second and goes before all other detectors. It gets fewer when one look takes more
than 55 ms, and none while the driving model drops frames. The three views share these looks. Nothing has to be compiled.

Before relying on it, look at `/dev/shm/heliora_vision/heliora_objects.json` on the comma after a drive: `ms` is the time of one look,
`hz` the looks a second and `pauses` how often it had to stop. Neither has been measured on a comma yet. Then record a few drives with
the option on and `HelioraLongitudinalSafety` off, and see what it reported.

## Sources

| What | Used for | License |
|---|---|---|
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Megvii | the network, unchanged | Apache-2.0, see `openpilot/selfdrive/modeld/models/LICENSE.YOLOX` |
| [PandaSet](https://huggingface.co/datasets/georghess/pandaset), Hesai and Scale AI | drives, for measuring | CC BY 4.0 |
| [COCO](https://cocodataset.org) | photos of animals, for measuring | annotations CC BY 4.0, only pictures under BY, BY-SA, no known restrictions or US government |
| [RoadObstacle21](https://zenodo.org/records/5281633), SegmentMeIfYouCan | photos of debris, for measuring | CC BY 4.0 |
| [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble), Google | boxes in `debris_test.json`, checked by eye | Apache-2.0 |

None of the pictures are in this repo.
