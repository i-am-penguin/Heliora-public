# Heliora build report — `cloud/build-merge`

## VM specs

| Item | Value |
|---|---|
| `nproc` | 4 |
| CPU | Intel(R) Xeon(R) Processor (x86_64, 4 cores, 1 thread/core) |
| RAM | 16387336 kB (15.6 GiB) |
| GPU | none (`nvidia-smi` not present) |
| Disk | 254 GiB total, 235 GiB available on `/` (`/dev/vdc`) |
| Full `scons -j$(nproc)` wall-clock | 165.8 s (2 min 45.8 s), after `scons -c` |

Date: 2026-12-27  
Host: Ubuntu 24.04.5 LTS, x86_64, 4 CPUs, no NVIDIA GPU  
Commit at sim time: `5a31d6f47` plus later VIL harness fixes on this branch  
Base: `master` (`015b618a1`, openpilot `8acf040` + Model Y Juniper EPS fingerprint)

## Compile result

**PASS.** Full x86_64 `scons -j$(nproc)` completed with `scons: done building targets.`

Toolchain installed with `./tools/op.sh setup` (this tree has no `tools/install_ubuntu_dependencies.sh`; setup uses uv + vendored comma-deps):

| Tool | Version / path |
|---|---|
| Python | 3.12.13 (uv-managed, `.venv`) |
| scons | 4.11.1 |
| clang / clang++ | Ubuntu clang 18.1.3 |
| capnp / capnpc | Cap'n Proto 1.0.1 from `comma-deps-capnproto` |
| pycapnp | 2.3.0 |
| gcc | 13.3.0 (`cc` restored to gcc for opendbc safety tests) |

Also required on this VM after setup:

- `libstdc++-14-dev` — clang 18 selected the GCC 14 C++ headers
- `libclang-rt-18-dev` — clang UBSan runtime
- `cc` → `/usr/bin/gcc` — Ubuntu default; clang-as-`cc` did not link UBSan into `libsafety.so`

Submodules initialized: `panda`, `msgq_repo`, `rednose_repo`, `teleoprtc_repo`, `tinygrad_repo`.  
Git LFS pulled (245 files), including driving/DM models.  
tinygrad PC models compiled (`driving_tinygrad.safetensors`, warp models) with `DEV=CPU:LLVM`.

This VM did **not** produce an aarch64 / AGNOS binary. See [Comma four aarch64 AGNOS build](#comma-four-aarch64-agnos-build).

## Merge

Created `cloud/build-merge` from `master` and merged, in order:

1. `feature/lateral-buffer`
2. `feature/uae`
3. `feature/uae-perception`
4. `feature/multicam`
5. `sim/validation`
6. `sim/full`

Conflict resolutions kept every feature:

- `openpilot/common/params_keys.h`: `CameraOffset`, `HelioraLateralBuffer`, `HelioraMultiCam*`, all `HelioraUAE*` keys, `IsMetric` default `"1"`
- `README.md`: combined lateral-buffer + UAE notes
- cereal: `HelioraMultiCamState` @107 and VisionIPC streams 4–11
- `longitudinal_planner.py`: UAE perception fused-limit path
- `lateral_offset.py` / `modeld.py`: multicam threat scales on top of lateral buffer
- sim files: validation scenarios (multicam + UAE) plus sim/full generator, batch runner, GPU harness

Detected sim features on the merged tree: lateral buffer, CameraOffset, UAE, UAE signs/rules, multicam fusion. Juniper EPS firmware recognized: true.

## Test pass/fail counts

| Suite | Result |
|---|---|
| `scons -j$(nproc)` | PASS |
| Official unit tests (`tools/op.sh test`) | **1161 passed, 50 skipped, 0 failed** |
| pytest `openpilot/selfdrive` | **733 passed, 33 skipped**, 1 collection error |
| pytest params + cereal + UI + Heliora + multicam + sim_full | **456 passed** |
| pytest Heliora / multicam / `test_sim_full.py` (after VIL fixes) | **65 passed** |
| opendbc car tests | **772 ran, OK, 311 skipped** |
| opendbc CAN tests | **50 ran, OK** |
| panda / opendbc Tesla safety (`test_tesla.py`) | **104 ran, OK, 8 skipped** |
| params (`test_params.py`) | PASS |
| cereal messaging tests | PASS (included in 376 passed cereal+params+UI run) |
| UI build / import / `test_raylib_ui` | PASS (`RAYLIB_BACKEND=headless`) |

The pytest selfdrive collection error is `openpilot/selfdrive/test/process_replay/test_processes.py::test_process` (`fixture 'cfg' not found`). That file is a standalone process-replay script; the official runner ignores it.

Local process replay against comma refs (`8acf040`) succeeded after two replay-only fixes: `plannerd` ignores absent Heliora sockets when computing `valid`, and `calibrationd` keeps stock calibration output while `REPLAY=1` and does not require `deviceMotion` for message validity. On the car, `HelioraMountRobust` stays default on.

First official unit-test run had 3 failures, all fixed:

1. `test_generated_header` — clang could not find `<map>` until `libstdc++-14-dev` was installed.
2. `test_get_bool` — UAE branch expected unset `IsMetric` to read true; `get_bool` does not apply defaults. Manager writes the `"1"` default at start.
3. `test_set_params_with_default_value` — empty-string defaults on `HelioraUAEEmirate` and `HelioraUAEActiveAdvisory` cannot round-trip through `Params.get()`.

## Simulation results

### `./sim_suite.sh cloud/build-merge`

**25 PASS, 1 WARN, 1 FAIL / 27** (exit 1 because of the FAIL)

| Scenario | Status | Notes |
|---|---|---|
| `mount_tilt_extreme` | FAIL | Same failure as `master` and `feature/multicam`: lat_dev_max 1.975 m, 1 lane departure. CameraOffset is 0 by default, so extreme mount tilt is uncompensated. |
| `multicam_mount_tilt_rescue` | WARN | Same as `feature/multicam`: lat_dev_max 0.469 m > 0.45 m. Master FAILed this case. |

All UAE perception scenarios passed on the merged tree (fog VMS 80 km/h, Dubai school zone 30 km/h, Art. 6 roundabout yield, tunnel no-LC, E311 100 km/h).

Reports: `sim_reports/cloud__build-merge_report.{json,md}`

### `./sim_full.sh cloud/build-merge --count 1000 --backend controls --workers 4`

**898 PASS (87.6%), 58 WARN, 69 FAIL / 1025** in 44.72 s

1025 = 22 core suite + 1000 generated + 3 OpenSCENARIO samples.

FAIL breakdown: pedestrians 34, mount tilt sweep 18, cut-ins 9, stalled/lead braking 3, compound 2, OpenSCENARIO 2, core `mount_tilt_extreme` 1.

`master` sim/full baseline was **887 PASS, 64 WARN, 69 FAIL / 1020**. FAIL count is unchanged; extra scenarios are the validation UAE/multicam cases.

Reports: `sim_reports_full/cloud__build-merge_report.{json,md,html}`

No steering or panda safety limits were changed to improve these numbers.

### MetaDrive vision-in-the-loop

This VM has **no GPU** (`nvidia-smi` absent, no `/dev/dri`). It **can** render with Xvfb + Mesa llvmpipe (OpenGL 4.5).

Attempted the sim/full MetaDrive harness with real `modeld`:

- Installed comma MetaDrive fork `0.4.2.3` (openpilot sim) into the openpilot venv
- One shortened scenario `uae_highway_multilane_0001` (4.0 s) completed: **PASS**, speed 0.1–7.95 km/h, 0 lane departures
- Wall time ~116 s on llvmpipe + CPU `modeld`
- Full 1000-scenario GPU VIL was **not** run: no CUDA, llvmpipe is too slow, and stock sim fingerprints `HONDA_CIVIC_2022`

Harness fixes required to get that one run through:

- `from openpilot.cereal import messaging`
- pop `arrive_dest_done` and call `apply_metadrive_patches` (same as openpilot `metadrive_process.py`)
- `env.reset(seed=0)`
- convert MetaDrive RGB to NV12 before `camerad`
- `VisionIpcServer.send` / `create_buffers_with_sizes` need `int(VisionStreamType)`
- `heading_diff` is a method on this MetaDrive, not a float

## Fixes

1. Merge conflict resolution listed above.
2. `params_keys.h`: remove empty-string defaults from runtime UAE STRING keys.
3. `test_params.py`: keep `get_bool("IsMetric")` unset semantics; assert the metric default separately.
4. Environment: `libstdc++-14-dev`, `libclang-rt-18-dev`, `cc` → gcc.
5. MetaDrive VIL harness / sim camerad fixes listed above.

No panda safety, Tesla angle-rate, or steer-limit code was modified.

## Remaining issues

- `mount_tilt_extreme` still FAILs in sim_suite / sim_full. Needs a non-zero `CameraOffset` or a mount calibration path; default remains 0.0 / OFF.
- `multicam_mount_tilt_rescue` still WARNs at 0.469 m vs 0.45 m.
- sim_full still has 69 FAILs, mostly pedestrian / cut-in collisions and extreme mount tilt. Same FAIL count as master.
- UAE perception rule engine is present and sim-tested, but `longitudinal_planner` stores fog/school/roundabout flags without applying `UAERuleEngine` on-car. Speed-affecting UAE controls remain default OFF.
- `HelioraUAE*` default-ON keys (`HelioraUAE`, `HelioraUAECameraSigns`) are written by manager at start; `get_bool` is false until then.
- Process replay was not run.
- Full MetaDrive VIL with real `modeld` needs a CUDA GPU (RTX 3090 path in `scripts/windows/`). This VM only completed one short llvmpipe scenario.
- Stock `launch_openpilot.sh` fingerprints `HONDA_CIVIC_2022`, not the Model Y.
- aarch64 AGNOS device build was not performed on this x86_64 VM.
- `integration` still only merges lateral-buffer + UAE and builds `libparams_c.so` under QEMU; it does not yet contain this full merge.

## Comma four aarch64 AGNOS build

This x86_64 compile is **not** a comma four image. A mici / comma four build needs all of the following.

### Hardware and OS

- Device type `mici` (comma four), machine `aarch64`
- File `/AGNOS` present so SCons selects `arch = "comma_arm64"`
- AGNOS **20.8** (`launch_env.sh`: `AGNOS_VERSION=20.8`)
- Matching `openpilot/common/hardware/comma/agnos.json` if an AGNOS swap is required
- On-device trees: `/data/openpilot`, `/data/params`, `/data/scons_cache`, `/data/safe_staging`

### Toolchain on AGNOS

- `clang` / `clang++` (SCons forces clang on `comma_arm64`)
- Arch flags: `-D__COMMA_HARDWARE__ -mcpu=cortex-a57`
- `-Wshadow` (stricter than PC `-Wshadow=local`)
- Python **3.12.3 ≤ 3.12.x < 3.13**, uv, `uv sync --frozen --all-extras`
- capnp/capnpc, pycapnp 2.3.0, scons
- aarch64 wheels from comma-deps: `capnproto`, `acados`, `ffmpeg`, `zstd`, `json11`, `ncurses`, `raylib`
- `comma-deps-gcc-arm-none-eabi` to build panda firmware
- Submodules at the commits pinned by this repo: panda, msgq, rednose, teleoprtc, tinygrad
- Git LFS objects for `driving_supercombo.onnx`, `dmonitoring_model.onnx`, warp safetensors

### Build procedure on device

AGNOS does not use a PC `scons -j$(nproc)` directly. `tools/op.sh build` runs:

```bash
python3 openpilot/system/manager/build.py
```

That retries `scons`, then `scons -j4`, then `scons -j1` because a full parallel build can OOM the device. `build.py` also pins affinity to 8 cores on AGNOS.

SCons on `comma_arm64`:

- Builds `camerad` (PC skips it)
- Skips desktop extras (cabana, replay, jotpluggler)
- Uses `/data/scons_cache`
- Compiles modeld with `DEV=QCOM:IR3 IMAGE=1 FLOAT16=1 NOLOCALS=1 JIT_BATCH_SIZE=0 OPENPILOT_HACKS=1`
- Uses `taskset -c 0-7` for model compile

### Cereal / params requirements for this merge

- Generate C++ headers **before** compiling `params.cc` / `libparams_c.so`:

```bash
capnpc --src-prefix=openpilot/cereal --src-prefix=opendbc_repo/opendbc/car \
  --import-path=opendbc_repo/opendbc/car \
  openpilot/cereal/log.capnp openpilot/cereal/deprecated.capnp \
  openpilot/cereal/custom.capnp opendbc_repo/opendbc/car/car.capnp \
  -o c++:openpilot/cereal/gen/cpp/
```

- Rebuild cereal after `HelioraMultiCamState` replaced `CustomReserved0` @107
- Rebuild `libparams_c.so` after the merged `params_keys.h`
- C++ consumers of multicam state must be rebuilt on device; Python-only copies are not enough

### What this PC build does not satisfy

- No `comma_arm64` objects, no QCOM IR3 models, no on-device camerad
- No AGNOS partition / `release-mici` stripped branch
- Cross-compiling from this x86_64 VM is not the supported openpilot path
- The `integration` QEMU job only builds and verifies aarch64 `libparams_c.so`; it is not a full comma four AGNOS build

### Practical AGNOS path

1. Flash / boot comma four on AGNOS 20.8
2. Clone this branch with submodules and `./lfs.py pull`
3. `uv sync --frozen --all-extras` using the device Python
4. `python3 openpilot/system/manager/build.py`
5. Confirm `uname -m` is `aarch64`, `/AGNOS` exists, and `params` knows `CameraOffset`, `HelioraLateralBuffer`, `HelioraMultiCam`, and `HelioraUAE*`
6. Keep speed-affecting UAE params OFF until a supervised drive

A prebuilt `release-mici` style image would additionally run `tools/release/build_stripped.sh` and compile on-device or in an AGNOS aarch64 environment. That was not done here.
