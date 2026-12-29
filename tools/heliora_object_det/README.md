# Road object detector

The model behind the `HelioraObjectDetector` option: people, cyclists, vehicles, animals (camels included) and debris, seen by the road
and wide cameras. The option is **off by default**.

`openpilot/selfdrive/heliora/models/heliora_objects.onnx` is YOLOX-Nano with two more classes, camel and debris. It was fine-tuned for
**one hour on a CPU**, with 400 labeled pictures from drives and 5,800 photos. A second hour on the same pictures made it no better, so the
recipe below uses five times as many pictures from drives, and can train a larger model.

The car's code is in `openpilot/selfdrive/controls/lib/heliora_detector`. It looks at three views in turn, all 640x256:

| View | Camera | Sees | A person at 50 m |
|---|---|---|--:|
| far | road, full resolution | the middle 31 degrees | 39 px |
| near | road, reduced | the whole width, 61 degrees | 18 px |
| wide | wide | crossing traffic close by | 9 px |

Each view costs the same as the 416x416 picture that was used before, in which that person had 12 px.

## Results

Measured by `evaluate.py` on 26 [PandaSet](https://pandaset.org) drives that were not used for training, turned into what a comma four sees.
The distances come from a laser scanner. A look counts from a certainty of 0.55, where the planner starts to act. The scores behind that
certainty were chosen on these same drives, so expect a little worse elsewhere.

Found in one look, far view (before: the detector as it was, on every fourth picture of the same drives):

| | 15-30 m | 30-45 m | 45-60 m | 60-80 m | 80-100 m |
|---|--:|--:|--:|--:|--:|
| people, before | 3% | 0% | 0% | 0% | 0% |
| people | 86% | 69% | 57% | 45% | 25% |
| vehicles, before | 72% | 33% | 12% | 2% | 0% |
| vehicles | 98% | 93% | 88% | 72% | 54% |

Error of one look, as if the camera were at the comma's height (distance: middle ± spread; to the side: spread):

| | 0-15 m | 15-30 m | 30-45 m | 45-60 m | 60-80 m | 80-100 m |
|---|--:|--:|--:|--:|--:|--:|
| people, distance | -1 ± 5% | -7 ± 9% | +10 ± 9% | +8 ± 15% | +1 ± 15% | -4 ± 16% |
| people, to the side | 0.4 m | 0.4 m | 0.9 m | 1.4 m | 1.6 m | 1.5 m |
| vehicles, distance | +7 ± 10% | +7 ± 11% | +4 ± 10% | +7 ± 14% | +1 ± 14% | +7 ± 20% |
| vehicles, to the side | 0.3 m | 0.3 m | 0.4 m | 0.6 m | 0.8 m | 1.1 m |

Before, vehicles were reported 76% too far away at 15-30 m and 158% at 30-45 m. Most of the error stays the same from one look to the next:
for people it changes by 5.5% in 0.2 s and 8% in 1 s.

Boxes on nothing per 1,000 looks in the far view, and how many of those were in our path: people 96 (2), vehicles 42 (0), animals 2 (0),
debris 56 (8). Someone the scanner's labels missed counts as nothing here.

Camels and debris don't occur in those drives, so they were measured in photos that were not used for training, shown at the size they would
have in the far view:

| Height in the view | 10 px | 16 px | 24 px | 40 px | 80 px |
|---|--:|--:|--:|--:|--:|
| camel (46 px at 50 m) | 2% | 27% | 56% | 74% | 84% |
| debris (half a meter high: 19 px at 30 m) | 12% | 27% | 51% | 43% | 46% |

Not measured: camels on real roads at night, heat haze, sand, and anything on the car itself.

## Train it on your GPU

This has not been run on a GPU yet. Every step was run on a CPU, with less data. Expect a few hours on an RTX 3090.

On Linux or WSL, from the root of this repo:

```bash
python3 -m venv ~/objdet && source ~/objdet/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy opencv-python-headless pandas requests remotezip transformers onnx onnxruntime loguru tabulate thop pycocotools scipy tqdm
git clone https://github.com/Megvii-BaseDetection/YOLOX ~/objdet/YOLOX && git -C ~/objdet/YOLOX checkout 6ddff4824372906469a7fae2dc3206c7aa4bbaee
curl -L -o ~/objdet/yolox_nano.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth
export PYTHONPATH=$PWD

# 1. Pictures and labels, about 12 GB. It can be stopped and started again.
python tools/heliora_object_det/prepare_data.py --out ~/objdet/data

# 2. Train. Eight workers feed the GPU, so give it as many CPU cores as you can.
python tools/heliora_object_det/train_objects.py --data ~/objdet/data --weights ~/objdet/yolox_nano.pth --yolox-root ~/objdet/YOLOX \
  --out ~/objdet/new.onnx --samples 2000000 --batch 64 --lr 1e-3

# 3. Compare the new model with the one in this repo, on drives that neither has seen.
python tools/heliora_object_det/evaluate.py --data ~/objdet/data
python tools/heliora_object_det/evaluate.py --data ~/objdet/data --model ~/objdet/new.onnx

# 4. Only if it is better.
cp ~/objdet/new.onnx openpilot/selfdrive/heliora/models/heliora_objects.onnx
```

`--size tiny` with `yolox_tiny.pth`, or `--size s` with `yolox_s.pth`, sees further but needs about six or ten times the computing
of nano. Measure `inferenceMs` in `helioraObjectTracks` on the comma before using one: the detector shares its GPU with the driving model.

A new model reports other scores for the same certainty. `SURE_SCORE` in `yolox.py` has the score of each kind from which the planner
acts. Set it again from the boxes on nothing that `evaluate.py` prints.

## On the comma

The comma runs a compiled copy, `openpilot/selfdrive/modeld/models/heliora_objects_tinygrad.safetensors`. **It isn't in git yet, and until it is
there the detector does nothing on the comma**, whatever the setting: it reports that it is unavailable. It can only be made on the comma,
because the compiler runs the model on that GPU to check the result. Over SSH, with the car off:

```bash
cd /data/openpilot && tools/heliora_object_det/compile_for_comma.sh
```

To keep it for the next install, commit the file with `git add -f`. A new model needs this again.
`custom.capnp` has a new object class, so the native programs need a rebuild as well.

Before relying on it, check that `inferenceMs` stays below 50 and that the driving model drops no frames, then record a few drives
with the option on and `HelioraLongitudinalSafety` off, and look at what it reported.

The planner does nothing with debris so far.

## Sources

| What | Used for | License |
|---|---|---|
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Megvii | network and COCO weights | Apache-2.0, see `openpilot/selfdrive/modeld/models/LICENSE.YOLOX` |
| [D-FINE](https://huggingface.co/ustc-community/dfine-large-obj2coco-e25), USTC | labels for the drives and camel photos (its small model for most camel photos) | Apache-2.0 |
| [PandaSet](https://huggingface.co/datasets/georghess/pandaset), Hesai and Scale AI | drives, for training and for measuring | CC BY 4.0 |
| [Open Images](https://storage.googleapis.com/openimages/web/index.html), Google | camel photos, outlines of debris | annotations CC BY 4.0, pictures CC BY 2.0 |
| [COCO](https://cocodataset.org) | ordinary photos | annotations CC BY 4.0, only pictures under BY, BY-SA, no known restrictions or US government |
| [RoadObstacle21](https://zenodo.org/records/5281633), SegmentMeIfYouCan | measuring debris only, never trained on | CC BY 4.0 |
| [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble), Google | boxes in `debris_test.json`, checked by eye | Apache-2.0 |

None of the pictures are in this repo.
