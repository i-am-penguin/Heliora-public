# Heliora full aarch64 prebuilt (comma four)

Native aarch64 prebuilt of **all Heliora features** for a **2026 Tesla Model Y Juniper (HW4, UAE)** on **comma four** (AGNOS, aarch64). Built on this Cloud Agent VM. GitHub Actions was **not** used.

`device` was not modified.

## VM used for the build

| Item | Value |
|---|---|
| `nproc` | 4 |
| CPU | Intel(R) Xeon(R) Processor, x86_64, 4 cores / 4 threads |
| RAM | 15 GiB visible (`MemTotal` 16387336 kB); hypervisor balloon present |
| GPU | none (`nvidia-smi` not present) |
| Host OS | Ubuntu 24.04.5 LTS, kernel 6.12.120+ |
| Disk | 254G, ~246G free at start |

The VM is x86_64, so the comma-four userspace was built by running the official AGNOS 20.8 aarch64 root filesystem under `qemu-aarch64-static` + binfmt.

## Source

Branch `cloud/aarch64-src` was created from `master` (`015b618a1`) and merged, keeping every feature:

| Branch | Head | Role |
|---|---|---|
| `master` | `015b618a1` | openpilot master + vendored opendbc + 2026 Model Y EPS fingerprint |
| `feature/lateral-buffer` | `a04d1455e` | `CameraOffset`, `HelioraLateralBuffer` |
| `feature/uae` | `31ae0fa7c` | UAE speed-limit decode/display, optional cap, keep-right, metric default |
| `feature/uae-perception` | `87be5d5dd` | UAE sign recognition, fusion, rule engine |
| `feature/multicam` | `45221f412` | cereal `helioraMultiCamState` @107, VisionIPC streams 4–11, multicam daemon |

Merge commit on `cloud/aarch64-src`: `3f16e38342b75beb447e4c7b2e961a1b92431141`

Conflicts in `README.md` and `openpilot/common/params_keys.h` were resolved by keeping every Heliora param and documenting all four features.

## Build method

1. Downloaded the comma four AGNOS system image referenced by `openpilot/common/hardware/comma/agnos.json`:
   `system-51242fd7fc3802fa56777cc442110a13c671015d6bbd5438bcff7d785c74813f.img.xz`
2. Converted the Android sparse image with `simg2img`, mounted it, and built an overlay chroot.
3. Confirmed AGNOS userspace:
   - Ubuntu 24.04.5
   - clang 20.1.2 (`clang-20` / `clang++-20`; `clang`/`clang++` were symlinked for SCons)
   - Python 3.12.3 in `/usr/local/venv`
   - glibc up to **GLIBC_2.39**, libstdc++ up to **GLIBCXX_3.4.33**
   - Qualcomm camera/media headers in `/usr/include/media`
4. Created `/AGNOS` so SCons selects `comma_arm64` (`-D__COMMA_HARDWARE__ -mcpu=cortex-a57`).
5. Created a writable `/dev/dma_heap/system` so VisionIPC builds the comma four **dmabuf** backend (`visionbuf_dmabuf.cc`), not the PC `visionbuf.cc` fallback.
6. AGNOS `capnpc` 1.0.1 does not accept `--src-prefix`. Cereal generation used the aarch64 `comma-deps-capnproto==1.0.1.post105` `capnpc`, which matches the repo lockfile generation and supports `--src-prefix`.
7. Ran openpilot SCons inside the AGNOS chroot (`scons -j4`) for the comma four target.

A full `scons` reached model compile and then stopped: tinygrad `DEV=QCOM:IR3` needs `/dev/kgsl-3d0` or `/dev/dri/renderD128`, which this VM does not have. Remaining native targets were then built explicitly, skipping QCOM model compile. Genuine `device` `*_tinygrad.safetensors` models were kept.

Panda firmware was rebuilt as `DEV-*-DEBUG` (no release cert on this VM). The prebuilt keeps the **device** panda signed images, which already match this tree’s panda submodule (`2ac5253d`).

## Rebuilt vs retained

### Rebuilt on AGNOS aarch64 (this VM)

| Artifact | Notes |
|---|---|
| `openpilot/common/libparams_c.so` | New Heliora params |
| `msgq_repo/msgq/_ipc.cpython-312-aarch64-linux-gnu.so` | cereal/msgq rebuild |
| `msgq_repo/msgq/visionipc/_visionipc.cpython-312-aarch64-linux-gnu.so` | VisionIPC streams 4–11, dmabuf backend |
| `openpilot/selfdrive/pandad/pandad` | Relinked against rebuilt cereal/msgq/common |
| `openpilot/system/loggerd/loggerd` | Rebuilt with AGNOS `media/msm_media_info.h` |
| `openpilot/system/loggerd/encoderd` | Same |
| `openpilot/system/loggerd/bootlog` | Same |
| `openpilot/system/camerad/camerad` | Rebuilt with AGNOS camera UAPI headers |
| `openpilot/selfdrive/locationd/models/generated/libcar.so` | rednose EKF |
| `openpilot/selfdrive/locationd/models/generated/libpose.so` | rednose EKF |
| `rednose_repo/rednose/helpers/ekf_sym_pyx.so` | nanobind extension |
| `openpilot/selfdrive/controls/lib/longitudinal_mpc_lib/acados_ocp_solver_pyx.so` | Cython solver |
| `openpilot/selfdrive/controls/lib/longitudinal_mpc_lib/c_generated_code/libacados_ocp_solver_long.so` | acados solver |
| `panda/tests/libpanda/libpanda.so` | host-side panda test lib, aarch64 |

SCons also copied AGNOS venv acados runtime libs:

- `libacados.so`, `libblasfeo.so`, `libhpipm.so`, `libqpOASES_e.so.3.1`

Generated sources kept in the prebuilt (same idea as `device`):

- `openpilot/cereal/gen/cpp/*`
- `openpilot/cereal/services.h`
- `msgq_repo/msgq/_ipc.pyi`, `msgq_repo/msgq/visionipc/_visionipc.pyi`
- locationd `car.cpp` / `pose.cpp`
- acados `c_generated_code/*`

### Retained from `device` (`07c6f1069`)

| Artifact | Why |
|---|---|
| `openpilot/common/hardware/comma/updater` | AGNOS updater binary; not rebuilt |
| `panda/board/obj/*.bin.signed` and bootstub images | Keep the firmware already shipped on `device` |
| `openpilot/selfdrive/modeld/models/*_tinygrad.safetensors` | QCOM IR3 compile needs the comma four GPU |
| acados vendor `.so` files if identical to AGNOS copies | Runtime libs from the AGNOS venv |

### Could not be built on this VM

| Item | Reason |
|---|---|
| tinygrad driving / DM / warp models | No Qualcomm GPU (`/dev/kgsl-3d0`, `/dev/dri/renderD128`) |
| ONNX sources | Repo LFS `fetchexclude = *`; device already ships compiled safetensors |
| Release-signed panda firmware | No `/data/pandaextra/certs/release` |
| GitHub Actions arm64 runner | Disabled for this task; all work stayed on this VM |

## Verification

Every staged userspace ELF is `ARM aarch64`. Panda MCU ELFs, if present, are ARM EABI5.

Rebuilt userspace ABI vs AGNOS (glibc 2.39 / GLIBCXX 3.4.33):

| Binary | NEEDED | Max GLIBC | Max GLIBCXX | Max CXXABI |
|---|---|---|---|---|
| `libparams_c.so` | libstdc++, libgcc_s, libc | 2.38 | 3.4.29 | 1.3.13 |
| `_ipc...so` | libstdc++, libgcc_s, libc | 2.34 | 3.4.32 | 1.3.13 |
| `_visionipc...so` | libstdc++, libgcc_s, libc | 2.34 | 3.4.32 | 1.3.13 |
| `pandad` | libstdc++, libgcc_s, libc | 2.38 | 3.4.32 | 1.3.13 |
| `loggerd` | libavformat.so.61, libavcodec.so.61, libavutil.so.59, libstdc++, libgcc_s, libc | 2.38 | 3.4.32 | 1.3.13 |
| `encoderd` | same FFmpeg libs + libm | 2.38 | 3.4.32 | 1.3.13 |
| `bootlog` | libstdc++, libgcc_s, libc | 2.38 | 3.4.32 | 1.3.13 |
| `camerad` | libstdc++, libm, libgcc_s, libc | 2.38 | 3.4.32 | 1.3.13 |
| `libcar.so` / `libpose.so` | libstdc++, libgcc_s, libc (+ libm on pose) | 2.17 | 3.4.32 | 1.3.9 |
| `ekf_sym_pyx.so` | libstdc++, libm, libgcc_s, libc | 2.34 | 3.4.32 | 1.3.13 |
| `acados_ocp_solver_pyx.so` | libacados_ocp_solver_long.so, libc | 2.17 | — | — |

These maxima match genuine `device` binaries (device `camerad`/`pandad`/`loggerd` already use GLIBC_2.38 and GLIBCXX_3.4.32). The earlier RC note of GLIBCXX ≤ 3.4.29 applied only to `libparams_c.so`; AGNOS libstdc++ provides 3.4.33.

NEEDED sets match the corresponding `device` binaries (FFmpeg SONAMEs `libavformat.so.61` / `libavcodec.so.61` / `libavutil.so.59`).

### Python / Params smoke tests (AGNOS chroot, aarch64, Python 3.12.3)

Passed:

- `import msgq`, `PubSocket` / `SubSocket` / `Poller`
- `from msgq.visionipc import VisionIpcServer, VisionIpcClient, VisionBuf`
- `VisionStreamType` Tesla streams 4 and 11
- `openpilot.common.params.Params` defaults for `CameraOffset`, `HelioraLateralBuffer`, `HelioraUAE*`, `HelioraMultiCam`, `HelioraMultiCamTapboxAddr`, `IsMetric`
- put/get round-trip: `CameraOffset=0.05`, `HelioraMultiCam=1`, tap-box addr
- `import openpilot.cereal.messaging`
- `import rednose.helpers.ekf_sym_pyx`

## Prebuilt layout

Branch `cloud/aarch64-full` follows `device`:

- `prebuilt` marker present
- `git_src_commit` = `3f16e38342b75beb447e4c7b2e961a1b92431141`
- no `.gitmodules` and no submodule `.git` files
- launch skips `build.py` when `prebuilt` exists

## On-device fallback

If this prebuilt does not boot or a process fails, rebuild on the comma four from source:

```bash
cd /data/openpilot
git fetch origin cloud/aarch64-src
git checkout -B cloud/aarch64-src origin/cloud/aarch64-src
git submodule update --init --recursive

# AGNOS capnpc may lack --src-prefix. If cereal generation fails:
#   pip install 'comma-deps-capnproto==1.0.1.post105'
#   export PATH="$(python3 -c 'import capnproto, os; print(os.path.join(os.path.dirname(capnproto.__file__), "install", "bin"))'):$PATH"

scons -j8
```

To return to the last known genuine prebuilt:

```bash
cd /data/openpilot
git fetch origin device
git checkout -B device origin/device
# reboot or restart manager
```

To return to the previous partial RC (only `libparams_c.so` rebuilt):

```bash
cd /data/openpilot
git fetch origin release-candidate
git checkout -B release-candidate origin/release-candidate
```

Do not flash DEBUG panda firmware from an off-device rebuild unless you intend to replace the `device` signed images.
