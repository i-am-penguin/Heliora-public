# Heliora final integration build

Installable prebuilt for a 2026 Tesla Model Y Juniper (China-built, HW4, UAE) on comma four. Source branch `cloud/final-src`. Prebuilt branch `cloud/final-full`. `device` was not modified.

## Merged heads

| Branch | Head | Notes |
|---|---|---|
| `feature/longitudinal-safety` | `bb7902375` | Latest night-crossing and perception-range governor |
| `feature/laneless` | `12ecd4c9e` | Night path stabiliser and laneless evaluation |
| `feature/fsd-parity` | `a3479dce2` | FSD overlays, Fleet nav default OFF |
| `cloud/uae-signs` | `caf18986a` | Detector stays default OFF |
| `feature/mount-robust` | merged earlier | Extended mount envelope |
| `cloud/side-fusion` | merged earlier | Side fusion |
| `cloud/tesla-can-vision` | merged earlier | Tesla CAN vision |
| `cloud/camera-tap` | not merged | Extra tap cables are not used |

No `gpu/*` branch and no `feature/speed-bumps` branch exist on the remote. `cloud/uae-signs` has no `METRICS.md`. Its report records held-out mAP@0.5 of 0.478 and real ArTS mAP@0.5 of 0.00, so the UAE sign detector ships OFF. Speed-bump detection, Tesla Fleet nav, and the fine-tuned driving model also ship OFF. The genuine device driving model is retained.

## Pass/fail

| Check | Result |
|---|---|
| Heliora unit tests after the latest merges | 260 passed, 0 failed, 0 skipped |
| Heliora unit tests after the replay and lint fixes | 187 passed, 0 failed |
| Navigation unit tests | 19 passed, 0 failed |
| Full scenario suite | 45 PASS / 45 |
| `mount_tilt_extreme` (+15 deg pitch, -6 deg yaw) | PASS, max lateral deviation 0.048 m, 0 lane departures |
| FSD scenario suite | 52/52 passed |
| Laneless evaluation | 16 PASS / 16 |
| Tesla process replay (`card`, `controlsd`, `plannerd`) | TEST SUCCEEDED |
| Juniper EPS fingerprint unit test | passed |
| ruff | passed |
| ty | passed |
| codespell | passed |
| check_shell, indentation, shebang, large files, nomerge | passed |
| Dependency count in `pyproject.toml` | 35 direct, limit 37 |
| Owner route `<dongle-id>/00000000--7a747f0735` | not reachable (comma API 404) |
| aarch64 Params smoke test | HelioraFSD on, sign detector off, Fleet nav off, mount robust on, longitudinal safety off |
| aarch64 msgq and VisionIPC import | passed |

`check_dependencies` measures the active virtualenv. A clean testing virtualenv on this VM reported 34 installed packages and 346 MiB, both under the limits. Installing the `tools` extra failed here because the downloaded `comma-deps-bootstrap-icons` wheel did not extract. That is a local download fault, not a source change.

## Native binaries

Rebuilt for aarch64 in the AGNOS 20.8 chroot:

- `openpilot/common/libparams_c.so`
- `msgq_repo/msgq/_ipc.cpython-312-aarch64-linux-gnu.so`
- `msgq_repo/msgq/visionipc/_visionipc.cpython-312-aarch64-linux-gnu.so`
- `openpilot/selfdrive/controls/lib/longitudinal_mpc_lib/acados_ocp_solver_pyx.so`

Retained aarch64 binaries, because their C/C++ sources did not change:

- `pandad`, `loggerd`, `encoderd`, `camerad`, `bootlog`
- genuine `*_tinygrad.safetensors` driving models

Checked ELFs are aarch64. Highest GLIBC symbol version on the checked set is `GLIBC_2.38`, which is within AGNOS 20.8 (`GLIBC` 2.39).

## Known limits

- The owner route logs are not public, so replay used the stock Tesla Model Y process-replay segment.
- FSD leaves the stock longitudinal plan unchanged when the only reasons are lead follow, a stationary lead, or a model stop. Traffic lights, stop signs, VRU, and the other FSD events still overlay braking.
- Optional Tesla messages (`SCCM_leftStalk`, `DAS_status2`, `DAS_road`) do not invalidate CarState when a log lacks them. On the car they are still read when present.
- GPU-trained models stay off until a `METRICS.md` says they meet target.
- Tinygrad model compilation needs the comma GPU and was not rerun under QEMU.
