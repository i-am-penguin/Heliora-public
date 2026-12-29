#!/usr/bin/env bash
# Rebuild the comma's native binaries from HEAD on an x86 Ubuntu 24.04 machine, and put them in this tree.
# Run it after a change to params_keys.h, cereal, msgq, camerad, loggerd, pandad, the planner's MPC or the locationd filters:
#   sudo apt-get install qemu-user-static clang-20
#   sudo scripts/install/build_prebuilt.sh
# It compiles inside the comma's own system image, so headers and libraries are the ones on the device.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." >/dev/null && pwd)"
WORK="${WORK:-/var/tmp/heliora_prebuilt}"
# sunnypilot's AGNOS 20.8-sunnypilot.1, see agnos.json in sunnypilot
IMAGE_URL="https://huggingface.co/sunnypilot/agnos/resolve/main/system-035b1f5a8fe1c41a0c4eecaaa06b8f0c131618620c65babe250af04aabf4f011.img.xz"
IMAGE_SHA256="087171b3819a383bde6fc67b82d4c81bd3f54a66c2cef377c641e527ac325078"

(( EUID == 0 )) || { echo "run this as root: it mounts the system image" >&2; exit 1; }
mkdir -p "${WORK}"/{image,upper,overlay,root,data}
[[ -z "$(ls -A "${WORK}/data")" ]] || { echo "${WORK}/data is not empty; remove it or set WORK to another directory" >&2; exit 1; }

cleanup() {
  mountpoint -q "${WORK}/root" && umount -R -l "${WORK}/root"
  mountpoint -q "${WORK}/image" && umount "${WORK}/image"
  return 0
}
trap cleanup EXIT

if [[ ! -f "${WORK}/system.raw" ]]; then
  curl -fL --retry 3 "${IMAGE_URL}" | xz -d > "${WORK}/system.img"
  echo "${IMAGE_SHA256}  ${WORK}/system.img" | sha256sum -c
  # Android sparse image to a plain ext4 one
  python3 -I - "${WORK}/system.img" "${WORK}/system.raw.part" << 'EOF'
import struct
import sys
with open(sys.argv[1], "rb") as f, open(sys.argv[2], "wb") as out:
  magic, _, _, _, chunk_header, block, blocks, chunks, _ = struct.unpack("<IHHHHIIII", f.read(28))
  assert magic == 0xED26FF3A
  for _ in range(chunks):
    kind, _, n, _ = struct.unpack("<HHII", f.read(chunk_header))
    if kind == 0xCAC1:  # raw
      out.write(f.read(n * block))
    elif kind == 0xCAC2:  # fill
      out.write(f.read(4) * (n * block // 4))
    elif kind == 0xCAC3:  # don't care
      out.seek(n * block, 1)
    else:  # checksum
      f.read(4)
  out.truncate(blocks * block)
EOF
  mv "${WORK}/system.raw.part" "${WORK}/system.raw"
fi

if [[ ! -e /proc/sys/fs/binfmt_misc/qemu-aarch64 ]]; then
  [[ -e /proc/sys/fs/binfmt_misc/register ]] || mount -t binfmt_misc none /proc/sys/fs/binfmt_misc
  grep -h aarch64 /usr/lib/binfmt.d/qemu-aarch64.conf | tr -d '\n' > /proc/sys/fs/binfmt_misc/register
fi

mount -o loop,ro "${WORK}/system.raw" "${WORK}/image"
mount -t overlay overlay -o "lowerdir=${WORK}/image,upperdir=${WORK}/upper,workdir=${WORK}/overlay" "${WORK}/root"
for d in proc sys dev; do
  mount --rbind "/${d}" "${WORK}/root/${d}"
  mount --make-rslave "${WORK}/root/${d}"
done
mount -t tmpfs tmpfs "${WORK}/root/tmp"
mount --bind "${WORK}/data" "${WORK}/root/data"

# clang runs natively and sees the image's files; the rest runs in qemu. The versions of clang are the same
mkdir -p "${WORK}/data/hostusr" "${WORK}/data/hostcc" "${WORK}/data/openpilot"
mount --bind /usr "${WORK}/root/data/hostusr"
mount -o remount,ro,bind "${WORK}/root/data/hostusr"
cat > "${WORK}/data/hostcc/clang" << 'EOF'
#!/bin/bash
H=/data/hostusr
mode=gcc
[[ "$0" == *++ ]] && mode=g++
exec "$H/lib64/ld-linux-x86-64.so.2" --library-path "$H/lib/llvm-20/lib:$H/lib/x86_64-linux-gnu" "$H/lib/llvm-20/bin/clang" \
  --driver-mode="$mode" --target=aarch64-linux-gnu -resource-dir /usr/lib/llvm-20/lib/clang/20 -fintegrated-cc1 "$@"
EOF
chmod +x "${WORK}/data/hostcc/clang"
cp "${WORK}/data/hostcc/clang" "${WORK}/data/hostcc/clang++"

git -C "${ROOT}" archive HEAD | tar x -C "${WORK}/data/openpilot"
python3 -I "${ROOT}/scripts/install/heliora_verify_release.py" --list-binaries | (cd "${WORK}/data/openpilot" && xargs rm -f)
for link in msgq_repo/msgq opendbc_repo/opendbc rednose_repo/rednose teleoprtc_repo/teleoprtc tinygrad_repo/tinygrad; do
  ln -sfn "${link}" "${WORK}/data/openpilot/$(basename "${link}")"
done

cat > "${WORK}/data/build.sh" << 'EOF'
source /etc/profile
set -e
cd /data/openpilot
export PATH="/data/hostcc:$PATH" PYTHONPATH=/data/openpilot HOME=/tmp
scons -j"$(nproc)" msgq_repo rednose_repo openpilot/common openpilot/cereal openpilot/system/camerad openpilot/system/loggerd \
  openpilot/selfdrive/pandad openpilot/selfdrive/locationd openpilot/selfdrive/controls/lib/longitudinal_mpc_lib
EOF
chroot "${WORK}/root" /bin/bash /data/build.sh

python3 -I "${ROOT}/scripts/install/heliora_verify_release.py" --list-binaries | while read -r name; do
  mkdir -p "$(dirname "${ROOT}/${name}")"
  install -m 755 "${WORK}/data/openpilot/${name}" "${ROOT}/${name}"
  case "${name}" in
    # 20 MB of debug info each, for generated math
    */libcar.so | */libpose.so) /usr/lib/llvm-20/bin/llvm-strip -g "${ROOT}/${name}" ;;
  esac
done
git -C "${ROOT}" rev-parse HEAD > "${ROOT}/git_src_commit"
TZ=UTC git -C "${ROOT}" show -s --date=format-local:%Y-%m-%dT%H:%M:%SZ --format=%cd HEAD > "${ROOT}/git_src_commit_date"
python3 -I "${ROOT}/scripts/install/heliora_verify_release.py" "${ROOT}"
echo "Add the binaries with: scripts/install/heliora_verify_release.py --list-binaries | xargs git add -f git_src_commit git_src_commit_date"
