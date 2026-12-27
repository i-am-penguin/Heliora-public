# Heliora installer and regression report

Date: 2026-12-27  
Branch: `cloud/installer` (based on `integration` / release-candidate source `8f0cd5bff`)  
`device` was not modified.

## VM specs

| Item | Value |
|---|---|
| `nproc` | 4 |
| CPU | Intel(R) Xeon(R) Processor, 4 cores, x86_64 |
| RAM | 15 GiB total (`free -h`); about 8.5 GiB available during reporting |
| GPU | none (`nvidia-smi` not available, no PCI display device, no `/dev/dri`) |
| Disk | 254G virtio disk, ~239G free after the build |
| OS | Linux 6.12.120+ x86_64 |

## What landed

- `scripts/install/heliora_install.sh` — one-command comma installer with deploy-key generation, wait-for-access, clone to `/data/openpilot.heliora`, prebuilt verification (`git_src_commit`, aarch64, free space), atomic swap with backup, params, reboot
- `scripts/install/heliora_rollback.sh` — restore backup, or reinstall `device`
- `scripts/install/heliora_healthcheck.sh` + `heliora_healthcheck.py` — post-boot process / panda safety / fault check with one-shot auto-rollback
- `--dry-run` on install, rollback, and health check
- `INSTALL.md` — non-developer install and rollback guide
- `openpilot/selfdrive/heliora/test_limits.py` — Heliora features stay inside stock Tesla steer/accel limits

## Installer checks

| Check | Result |
|---|---|
| `shellcheck -x -P scripts/install scripts/install/*.sh` | pass |
| `scripts/lint/check_shell.py` | pass |
| `scripts/install/test_heliora_install.sh` | 16 passed, 0 failed |

The off-device installer test covers dry-run, deploy-key generation, clone/verify/swap, param writes, boot-hook install, backup rollback, and rejection of a mismatched `git_src_commit`.

## Unit and safety tests

| Suite | Result |
|---|---|
| `openpilot/selfdrive/heliora/test_uae.py` + `test_limits.py` + `modeld/tests/test_lateral_offset.py` | 70 passed |
| `openpilot/selfdrive/heliora/test_limits.py` alone | 13 passed |
| `opendbc_repo/opendbc/car/tesla/tests/test_tesla.py` | 3 passed |
| Tesla safety tests | 97 passed, 53 skipped, 76 subtests passed |

`panda/tests/safety` is not present on this panda revision (`2ac5253`). comma moved car safety modes and Tesla safety tests into opendbc ([panda#2143](https://github.com/commaai/panda/pull/2143)). The Tesla safety suite was run from `opendbc_repo/opendbc/safety/tests/test_tesla.py` with `SAFETY_UBSAN_TRAP=1`.

Stock limits asserted by `test_limits.py`:

- Tesla steer angle max 360 deg
- Tesla accel window 2.0 / -3.48 m/s²
- Heliora lateral buffer ≤ 0.25 m and ≤ 0.10 m/s
- UAE speed cap never raises the cruise target
- UAE curve slow-down is more conservative than stock

## Process replay: master vs release-candidate source

Public Tesla Model Y CI segment: `aebd8f1d4ea16066|000002d8--5850d3ea5c--2`

Both trees were built with `scons -j4` and replayed with:

```bash
openpilot/selfdrive/test/process_replay/test_processes.py --whitelist-cars TESLA
```

| Tree | Commit | vs comma CI refs (`8acf04083`) |
|---|---|---|
| `master` | `015b618a1` | TEST SUCCEEDED (`controlsd`, `card`, `plannerd`, `lagd`) |
| release-candidate source (`integration`) | `8f0cd5bff` | TEST SUCCEEDED (`controlsd`, `card`, `plannerd`, `lagd`) |

Direct master vs integration log compare (`compare_logs.py`, ignoring `logMonoTime`):

| Process | Output diffs |
|---|---|
| `controlsd` | none |
| `lagd` | none |
| `card` | `carState.cumLagMs` only (5971 timing samples). No fingerprint, controls, or CAN output diffs |
| `plannerd` | `longitudinalPlan.processingDelay` (1200) and `longitudinalPlan.solverExecutionTime` (1185) only. No plan speed/accel diffs |

Those remaining diffs are runtime timing fields. Default Heliora params (lateral buffer off, UAE speed control off, curve slow-down off) did not change Tesla control, plan, or lag outputs on this segment.

`modeld` was not replayed: process replay excludes vision processes by default, and this VM has no GPU.

## Public Tesla Model Y route replay through Heliora controls

Logs from comma's public `openpilotci` container:

| Route / segment | Buffer max | Logged steer max | Logged accel range | Result |
|---|---|---|---|---|
| `aebd8f1d4ea16066\|000002d8--5850d3ea5c--2` | 0.000 m | 7.178 deg | [-2.009, 0.548] | PASS |
| `aebd8f1d4ea16066\|000002d8--5850d3ea5c--1` | 0.250 m | 5.438 deg | [-1.395, 0.705] | PASS |
| `aebd8f1d4ea16066\|000002d8--5850d3ea5c--3` | 0.000 m | 275.343 deg | [-2.005, 1.953] | PASS |
| `2c912ca5de3b1ee9\|0000025d--6eb6bcbca4--4` | 0.250 m | 24.300 deg | [-0.854, 0.745] | PASS |

On every route the Heliora buffer stayed ≤ 0.25 m, logged steer stayed ≤ 360 deg, and logged accel stayed inside the stock Tesla window.

## Notes

- The installer clones the private repo over SSH with a read-only deploy key stored in `/data/heliora_deploy`.
- `device` remains the known-good fallback and was not edited.
- This VM is x86_64, so aarch64 binary checks were exercised by the installer's `file` checks on real RC artifacts only in logic; the off-device test skipped architecture checks with `HELIORA_SKIP_ARCH_CHECK=1`.
- Health-check auto-rollback was unit-tested off device. It has not been run on a physical comma four.
