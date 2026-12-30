# Speed bump detector: training recipe

The car already knows how to slow down for a bump (`openpilot/selfdrive/heliora/speed_bumps.py`).
It has no eyes yet: **no trained model is in this repo**, `HelioraSpeedBumps` is off, and nothing
changes on the road until both are true:

1. a model is at `openpilot/selfdrive/heliora/models/heliora_speed_bumps.onnx` and passes the checks below;
2. `HelioraSpeedBumps` is turned on.

## Model

YOLOX-Nano, one class, 416x416 BGR 0-255 input. The input is a crop around the horizon at the
road camera's own resolution, not a shrunken frame, because a bump 40 m away is only a few pixels tall.
On the comma it is compiled with tinygrad (`modeld/SConscript`) like the driving model, so it does not
need `onnxruntime`. Rebuild on the comma after adding the ONNX file, together with the prebuilt
params library, which must learn the new `HelioraSpeedBumps` option.

## Data

| Source | Licence | What it adds |
| --- | --- | --- |
| [speed-breaker-rumbler-dataset](https://huggingface.co/datasets/Aditya2302/speed-breaker-rumbler-dataset) | CC BY 4.0 | 967 images with boxes, about 200 of them at night. File names tell the source: `VID*` night, `Copy of*` mostly unpainted or faded |
| [Speed Hump/Bump Dataset](https://data.mendeley.com/datasets/xt5bjdhy5g/1) | CC BY 4.0 | More painted and unpainted bumps, no boxes. About 380 images of the set above come from here, so remove duplicates before splitting |
| [Speed&Unmarked Bumps](https://universe.roboflow.com/qu-j2rlc/speed-unmarked-bumps) | CC BY 4.0 | 247 images, with an "Unmarked Bump" class |
| [Marked Speed Bump Speed Breaker Dataset (India)](https://data.mendeley.com/datasets/bvpt9xdjz8) | CC BY 4.0 | 965 painted bumps, many under tree shadows, cut close and without boxes. 175 were used, with boxes from their stripes that were checked by eye |
| [openpilot's public test drives](https://github.com/commaai/openpilot/blob/master/openpilot/selfdrive/test/process_replay/test_processes.py) and comma's demo drive | public test data, not copied here | Road camera video by day and night from many countries: shadows, tar lines, road text and crossings, which must not count as bumps, and a few real bumps |
| UAE night and service road footage | | The largest gap. Label drafts can come from `tools/heliora_side_det/teacher.py` (OWLv2, Apache-2.0) with the query "a speed bump on the road" |

- The first set's authors say all sources are CC BY 4.0, but some pictures carry stock photo watermarks. Drop those before training a model that will be published.
- Do not use `Aditya2302/yolov8x-speed-breaker` or other Ultralytics weights: they are AGPL-3.0.
- Do not use comma5k: its licence is for internal use only and bans derivative works.
- Never use `sim-holdout-v3` or `user-drives-v1`.

## Train

```bash
git clone --depth 1 https://github.com/Megvii-BaseDetection/YOLOX /tmp/YOLOX
curl -L -o /tmp/yolox_nano.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth
hf download Aditya2302/speed-breaker-rumbler-dataset dataset1.zip --repo-type dataset --local-dir /tmp/bumps
unzip /tmp/bumps/dataset1.zip -d /tmp/bumps
PYTHONPATH=. python tools/heliora_bump_det/drive_frames.py --out /tmp/train_drives --model earlier.onnx --segments VIDEO:LOG ...
PYTHONPATH=. python tools/heliora_bump_det/drive_frames.py --out /tmp/other_drives --segments VIDEO:LOG ...
PYTHONPATH=. python tools/heliora_bump_det/train_bumps.py --data /tmp/bumps/dataset1 --close-ups /tmp/india --drives /tmp/drive_bumps \
  --background /tmp/train_drives/background --hard /tmp/train_drives/hard --val-background /tmp/other_drives/background \
  --weights /tmp/yolox_nano.pth --yolox-root /tmp/YOLOX --out /tmp/heliora_speed_bumps.onnx --epochs 300
```

- A GPU is used when there is one. The same command runs on a CPU, at about a minute per epoch on four cores.
- `drive_frames.py` cuts bump-free frames out of drives, and everything an earlier model wrongly took for a bump (`hard/`).
  Look through both and move real bumps to the `--drives` folder. Leave `--model` out if there is no earlier model.
- `--close-ups` and `--drives` are optional, in the same `images/` and `labels/` layout. Keep whole drives on one side of the split.
- 40% of the training crops have no bump, and half of those are earlier mistakes. Most bumps are blended into a road camera frame at the
  size and height they would have there. Without that, bumps only ever appear in phone photos, and the model learns to tell cameras apart.
- Repeat: train, collect the new mistakes on the training drives, train again from the last `.pth`.

## Results so far

Trained **on a CPU only**, 85 epochs on top of the 30-epoch trial, with 90 one-minute public drives for training and 92 from other cars for the test.

| Test | Trial | Now |
| --- | --- | --- |
| Slowdowns in 61 min of held-out drives under 80 km/h | 33 | 1, at a painted STOP before a stop sign |
| Slowdowns in 8.4 min of comma's demo drive, highway included | 1 | 0 |
| Painted bumps found at 28 m, blended into held-out drives | 24 of 73 | 67 of 73 |
| Unpainted, same test | 2 of 26 | 20 of 26 |
| Night, same test | 8 of 34 | 25 of 34 |
| Painted, unpainted and night at 28 m, as photographed | 67, 23, 32 | 67, 23, 32 |

Not good enough to turn on, so **the model is not in the repo**:

- The held-out drives hold one clear raised hump, a low European one with white triangles. The trial model slowed for it, this one does not:
  it sees the hump in only a few frames.
- Blended bumps are a stand-in. No recall has been measured on real UAE bumps, and one hour of drives is too short to prove one false slowdown per hour.
- Some training pictures carry stock photo watermarks and must be dropped first.

Next, on a GPU: 300 epochs or more, without the watermarked pictures, with real bumps filmed by the car.

## Checks before turning it on

1. `train_bumps.py` prints recall for painted, unpainted and night bumps at 40, 28 and 20 m. The simulator
   (`tools/heliora_sim/speed_bump_scenarios.py`) assumes 85% per frame by day out to 38 m and 55% at night out to 22 m, so aim for that.
2. `check_drive.py` runs the whole chain on recorded drives. Use several hours of bump-free city driving, day and night,
   and accept at most one slowdown per hour.
3. Compile it on the comma and check that `helioraSpeedBumps.inferenceMs` stays under 30 ms (not measured yet) and that `modeld` drops no frames.
4. Drive over known bumps with a driver ready to brake. Check that the bump stays in view down to about 14 m. If the bonnet hides
   it earlier, raise `BLIND_M` in `speed_bumps.py`.
