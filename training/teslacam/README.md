# Heliora TeslaCam ingestion (training/teslacam)

Turns the dashcam clips a Tesla Model Y writes to its USB drive into training data for the
Heliora driving model. Since firmware 2025.44.25, Tesla embeds per-frame telemetry in the
video itself (an H.264/H.265 SEI "user data unregistered" message carrying a `SeiMetadata`
protobuf, see https://github.com/teslamotors/dashcam). This package reads that telemetry,
pairs the six camera clips of every minute, and builds samples in the same shape as
`training/data/comma2k19.py::SegmentSample`.

## What telemetry is extracted

One record per video frame, from the SEI protobuf (`proto/dashcam.proto`):

| field | meaning |
|---|---|
| `version` | SEI metadata version |
| `gear_state` / `gear` | PARK, DRIVE, REVERSE, NEUTRAL |
| `frame_seq_no` | car frame counter |
| `vehicle_speed_mps`, `speed_signed_mps` | speed (signed negative in reverse) |
| `accelerator_pedal_position` | pedal fraction |
| `steering_wheel_angle` | steering wheel angle, degrees |
| `blinker_on_left`, `blinker_on_right` | turn signals |
| `brake_applied` | brake pedal |
| `autopilot_state` / `autopilot` | NONE, SELF_DRIVING, AUTOSTEER, TACC |
| `latitude_deg`, `longitude_deg`, `heading_deg` | GPS position and heading (0/0 treated as missing) |
| `linear_acceleration_mps2_x/y/z` | accelerometer |

Each record is aligned to the video frame it belongs to and gets `frame_idx`, `t_clip`
(presentation time in the clip) and `t_session` (time across consecutive minutes).
The parser matches Tesla's official `sei_extractor.py` output on the same clip (tested).

## Install

```bash
pip install -r training/teslacam/requirements.txt   # numpy scipy opencv pandas pyarrow pytest
# ffmpeg must be on PATH (decoding + HEVC export)
```

## Usage

Run from the repo root.

```bash
# 1. See what is on the drive (groups clips by minute and camera, checks SEI presence)
python -m training.teslacam scan /path/to/TeslaCam --manifest manifest.json

# 2. Dump telemetry of one clip (.csv or .parquet; --official-csv mimics Tesla's tool)
python -m training.teslacam extract /path/to/TeslaCam/RecentClips/2026-12-27_16-30-00-front.mp4 -o telemetry.csv

# 3. Build openpilot-format samples for every driving session
python -m training.teslacam build /path/to/TeslaCam -o ~/heliora-data/teslacam_samples --stride 3

# 4. Align TeslaCam telemetry with a comma four route (speed + steering cross-correlation)
python -m training.teslacam sync telemetry.parquet /path/to/route/rlog.zst

# 5. Produce comma2k19-style segments that training/train.py reads via --extra-data-dir
python -m training.data.teslacam_hook --teslacam-dir /path/to/TeslaCam --out-dir ~/heliora-data/teslacam_segments
```

`scan` accepts either the drive root or the `TeslaCam` folder, and walks
`RecentClips/`, `SavedClips/<event>/`, `SentryClips/<event>/` and `TrackModeClips/`.
Consecutive minutes in the same folder are chained into sessions.

Generate fake clips with injected SEI (used by the tests):

```bash
python -m training.teslacam.synthetic /tmp/fake_usb --minutes 2
```

## Sample format

`build` writes, per session, `<session>.npz`, `<session>.index.csv`,
`<session>.telemetry.parquet`, `<session>.traj.npz` and `<session>.meta.json`.

| array | shape / dtype | notes |
|---|---|---|
| `new_img` | [N, 2, 6, 128, 256] uint8 | front camera warped to the openpilot main and wide model frames, YUV420 6-channel |
| `desire` | [N, 8] float32 | one-hot; laneChangeLeft/Right when a blinker coincides with a lane change |
| `traffic_convention` | [N, 1, 2] float32 | default (1, 0) = right-hand traffic (UAE) |
| `action_t` | [N, 1, 2] float32 | (0.2, 0.2) |
| `target_plan` | [N, 33, 15] float32 | pos3, vel3, acc3, euler3, orient_rate3 in the ego frame (+x forward, +y right, +z down), 10 s horizon |
| `target_action` | [N, 2] float32 | desired lateral and longitudinal acceleration |
| `v_ego` | [N] float32 | |
| `side_<camera>` | [N, 6, 128, 256] uint8 | left/right repeater and pillar frames nearest each sample |
| `flag_*`, `usable_for_training` | [N] bool | autopilot engaged, FSD, autosteer, TACC, lane change, blinker, turning, braking, low speed, reverse/park, stopped, adjacent left/right, missing SEI |

The future trajectory comes from GPS position + heading when GPS is present and consistent
with the speed; otherwise it is integrated from speed and steering angle with a bicycle
model (Model Y wheelbase 2.89 m, steering ratio 12). The steering sign is learned from GPS
heading when possible.

```python
from training.teslacam.dataset import iter_teslacam_samples
for s in iter_teslacam_samples("~/heliora-data/teslacam_samples", exclude_autopilot=False):
    s.new_img, s.target_plan, s.target_action, s.side_frames, s.flags
```

## Training pipeline hook

`training/data/teslacam_hook.py` imports `training.teslacam.ingest.prepare_teslacam(src, dst)`
(implemented in `training/teslacam/prepare.py`). It writes one comma2k19-style segment per session:

```
<dst>/<session>/0/video.hevc                 front camera, re-encoded to HEVC
<dst>/<session>/0/global_pose/frame_positions      ECEF (N, 3)
<dst>/<session>/0/global_pose/frame_orientations   device-to-ECEF quaternion (N, 4) w, x, y, z
<dst>/<session>/0/global_pose/frame_velocities     ECEF (N, 3)
<dst>/<session>/0/global_pose/frame_times          seconds
<dst>/_heliora_samples/                      the npz samples with side cameras and flags
```

On Windows, `training/windows/heliora_train.ps1 -TeslaCamDir "E:\TeslaCam"` runs this hook
through WSL and adds the segments to training and evaluation automatically.

## Collecting footage from a Model Y (USB drive or TeslaUSB)

Tesla requirements (owner's manual, "USB Drive Requirements for Recording Videos"):
at least 64 GB, sustained write speed of at least 4 MB/s, USB 2.0 compatible, formatted
exFAT (or FAT32 / ext3 / ext4; **not NTFS**), with a folder named `TeslaCam` at the top level.

1. **Format the drive** as exFAT and create an empty `TeslaCam` folder in its root.
   On the car you can also use Controls > Safety > Format USB Drive, which formats and creates the folder.
2. **Plug it in** to the glovebox USB port if the car has one (Tesla's preferred dashcam port),
   otherwise a front USB port in the centre console. Rear ports are charge-only.
3. **Turn on recording**: Controls > Safety > Dashcam, and tap the dashcam icon so it shows recording.
   Sentry clips are saved too if Sentry Mode is on.
4. **Drive normally in the UAE**, ideally including highways (Sheikh Zayed Rd, E11, E311), city streets,
   roundabouts, lane changes, night, rain and dusty/hazy days, and some drives with Autosteer off so the
   data shows human driving. Save interesting moments by tapping the dashcam icon or honking (if configured);
   saved clips go to `SavedClips` and are not overwritten.
5. **Copy the footage off**: park, tap the dashcam icon > pause/eject (or Controls > Safety), remove the drive,
   and copy the whole `TeslaCam` folder to the PC. Keep the original file names
   (`YYYY-MM-DD_HH-MM-SS-<camera>.mp4`); the timestamp and camera name are how clips are grouped.
   RecentClips is a rolling buffer (about an hour), so copy it regularly.
6. **Check the firmware** is 2025.44.25 or newer so the clips carry SEI telemetry.
   `python -m training.teslacam scan <folder>` warns about clips with no SEI.

### TeslaUSB (Raspberry Pi as the dashcam drive)

[TeslaUSB](https://github.com/cimryan/teslausb) makes a Raspberry Pi (Zero W / Zero 2 W / Pi 4)
appear to the car as a USB drive. The car records to the Pi exactly as to a normal drive, and when
the Pi joins your home Wi-Fi it copies the clips to a share (Samba/Windows share, NAS) automatically,
so you never have to pull the drive.

1. Flash Raspberry Pi OS Lite to the Pi's microSD card and follow the TeslaUSB setup instructions
   (archive share, Wi-Fi, camera/drive sizes).
2. Connect the Pi's USB data port to the car's dashcam USB port with a data cable.
3. After drives, the Pi syncs `TeslaCam` to the archive. Point the ingestion at the synced copy:
   `python -m training.teslacam build /path/to/archive/TeslaCam -o <out>`, or on Windows
   `.\heliora_train.ps1 -TeslaCamDir "<archive>\TeslaCam"`.
4. TeslaUSB keeps the same folder layout and file names, so nothing else changes.

If you also record comma routes on the same drives, `sync` lines the TeslaCam telemetry up with the
comma rlog by cross-correlating speed (steering is used as a cross-check, sign-independent), so the
comma's own logs and the Tesla cameras can be used together.

## Tests

```bash
python -m pytest training/teslacam/tests -q -p no:cacheprovider
```

The tests build small synthetic six-camera clips (10 fps, 34 s, low resolution) with injected SEI,
so they stay well under 2 GB of memory. Run them without parallel workers.

## Limitations

- Only clips from firmware 2025.44.25 or later carry SEI telemetry. Older clips, and clips whose
  metadata was stripped by a re-encode or editor, have no speed/steering/GPS and are not usable for targets.
- SEI has no lane lines, no nearby-vehicle positions and no pedal torque; adjacent-vehicle flags are only
  filled if an external label CSV is supplied (`--adjacent-labels`).
- GPS in SEI is consumer-grade (roughly metre-level, ~1 Hz-like updates held per frame); the bicycle model
  is used when GPS is missing or inconsistent.
- The front-camera warp assumes a ~100 degree horizontal FOV pinhole model and zero mounting rotation unless
  a calibrated `CameraModel` is passed; real HW4 lenses have some distortion that is not corrected.
- The comma2k19 export re-encodes the front camera to HEVC and keeps every frame, including reverse/parked
  frames; filter with the npz flags when using the npz samples directly.
- Sessions are split when consecutive clip timestamps are more than 90 s apart.
- Validated on synthetic clips with Tesla-format SEI and against Tesla's reference extractor; not yet on
  footage from this specific car.
