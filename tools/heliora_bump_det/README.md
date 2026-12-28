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
| comma's public demo drive, or any drive checked by eye to have no bumps | | Road joints, bridge shadows, stop lines and crossings, which must not count as bumps |
| UAE night and service road footage | | The largest gap. Label drafts can come from `tools/heliora_side_det/teacher.py` (OWLv2, Apache-2.0) with the query "a speed bump on the road" |

- The first set's authors say all sources are CC BY 4.0, but some pictures carry stock photo watermarks. Drop those before training a model that will be published.
- Do not use `Aditya2302/yolov8x-speed-breaker` or other Ultralytics weights: they are AGPL-3.0.
- Never use `sim-holdout-v3` or `user-drives-v1`.

## Train

```bash
git clone --depth 1 https://github.com/Megvii-BaseDetection/YOLOX /tmp/YOLOX
curl -L -o /tmp/yolox_nano.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth
hf download Aditya2302/speed-breaker-rumbler-dataset dataset1.zip --repo-type dataset --local-dir /tmp/bumps
unzip /tmp/bumps/dataset1.zip -d /tmp/bumps
PYTHONPATH=. python tools/heliora_bump_det/train_bumps.py --data /tmp/bumps/dataset1 \
  --background /tmp/bump_free/train --val-background /tmp/bump_free/val \
  --weights /tmp/yolox_nano.pth --yolox-root /tmp/YOLOX --out /tmp/heliora_speed_bumps.onnx --epochs 200
```

The script drops pictures that are turned on their side, keeps pictures of one scene in one split,
shows night and unpainted bumps more often, and darkens a third of the samples.

A trial run of 30 epochs on a CPU, with only the first data set, shows that the recipe works but not that it is safe:

- Bumps found at 28 m in photos kept out of training: 67 of 73 painted, 23 of 26 unpainted, 32 of 34 at night.
- comma's demo drive, where frames of the first 7 minutes were training background: no slowdown in 4.0 min of highway
  (speed limit check removed), but 1 false slowdown in 3.8 min of city driving, at tree shadows across painted arrows.
  That is far too many, so the trial model is not in the repo. More bump-free city footage with shadows is the first thing to add.

## Checks before turning it on

1. `train_bumps.py` prints recall for painted, unpainted and night bumps at 40, 28 and 20 m. The simulator
   (`tools/heliora_sim/speed_bump_scenarios.py`) assumes 85% per frame by day out to 38 m and 55% at night out to 22 m, so aim for that.
2. `check_drive.py` runs the whole chain on recorded drives. Use several hours of bump-free city driving, day and night,
   and accept at most one slowdown per hour.
3. Compile it on the comma and check that `helioraSpeedBumps.inferenceMs` stays under 30 ms (not measured yet) and that `modeld` drops no frames.
4. Drive over known bumps with a driver ready to brake. Check that the bump stays in view down to about 14 m. If the bonnet hides
   it earlier, raise `BLIND_M` in `speed_bumps.py`.
