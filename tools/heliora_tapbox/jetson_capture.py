"""
Jetson capture-to-tap-box bridge.

Preferred live path on the vehicle:
  DS90UB9702 CSI-2 -> Tegra VI -> /dev/videoN -> GStreamer (NVMM) -> HMC1 frames.

Argus is the NVIDIA ISP stack for Bayer sensors wired directly to CSI. A TI
deserializer already packetizes CSI-2, so this bridge uses V4L2, not Argus.
The YAML next to the device-tree overlays records the intended V4L2 caps.

When no deserializer is present, `build_bridge_sources("mock")` uses the mock
rig so CI can exercise the same TapBoxService path.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tools.heliora_tapbox.cameras import (
  MODEL_Y_JUNIPER_HW4_CAMERAS,
  TeslaCameraId,
)
from tools.heliora_tapbox.capture import CameraSource, V4L2Source
from tools.heliora_tapbox.deserializer import (
  DeserializerConfig,
  DeserializerModel,
  FpdLinkDeserializer,
  TapMode,
)
from tools.heliora_tapbox.i2c_backend import LinuxI2CBackend
from tools.heliora_tapbox.mock_deserializer import QUAD_PORT_CAMERA_MAP, build_mock_rig
from tools.heliora_tapbox.service import TapBoxService


JETSON_DIR = Path(__file__).resolve().parent / "jetson"
V4L2_CONFIG_PATH = JETSON_DIR / "v4l2_argus.yaml"


def gstreamer_pipeline(device: str, native_w: int, native_h: int, stream_w: int, stream_h: int) -> str:
  """Jetson NVMM pipeline: V4L2 -> nvvidconv scale -> BGR appsink."""
  parts = [
    f"v4l2src device={device} io-mode=2",
    f"video/x-raw,width={native_w},height={native_h}",
    f"nvvidconv ! video/x-raw,width={stream_w},height={stream_h},format=BGRx",
    "videoconvert ! video/x-raw,format=BGR",
    "appsink drop=true sync=false",
  ]
  return " ! ".join(parts)


def init_live_deserializer(
  tap_mode: TapMode = TapMode.IN_CAR_RX_ONLY,
  model: DeserializerModel = DeserializerModel.DS90UB9702,
  i2c_bus: str = "/dev/i2c-2",
  i2c_addr: int = 0x3D,
) -> FpdLinkDeserializer:
  backend = LinuxI2CBackend(i2c_bus)
  backend.open()
  cfg = DeserializerConfig(model=model, tap_mode=tap_mode, i2c_addr=i2c_addr, poc_enable=False)
  deser = FpdLinkDeserializer(backend, cfg)
  deser.initialize()
  return deser


def build_bridge_sources(
  mode: str,
  cam_ids: tuple[TeslaCameraId, ...] | None = None,
) -> dict[TeslaCameraId, CameraSource]:
  if mode == "mock":
    rig = build_mock_rig(tap_mode=TapMode.IN_CAR_RX_ONLY)
    return rig.sources
  if mode == "v4l2":
    ids = cam_ids or tuple(QUAD_PORT_CAMERA_MAP.values())
    sources: dict[TeslaCameraId, CameraSource] = {}
    for cid in ids:
      sources[cid] = V4L2Source(MODEL_Y_JUNIPER_HW4_CAMERAS[cid], use_gstreamer=True)
    return sources
  raise ValueError(f"Unknown bridge mode: {mode}")


def main() -> int:
  parser = argparse.ArgumentParser(description="Heliora Jetson capture-to-tap-box bridge")
  parser.add_argument("--mode", choices=["mock", "v4l2"], default="mock")
  parser.add_argument("--tap-mode", choices=[m.value for m in TapMode], default=TapMode.IN_CAR_RX_ONLY.value)
  parser.add_argument("--target-ip", default="192.168.77.1")
  parser.add_argument("--port", type=int, default=5810)
  parser.add_argument("--fps", type=float, default=20.0)
  parser.add_argument("--ticks", type=int, default=None)
  parser.add_argument("--i2c-bus", default="/dev/i2c-2")
  parser.add_argument("--deser-addr", default="0x3d")
  args = parser.parse_args()

  if args.mode == "v4l2":
    init_live_deserializer(
      tap_mode=TapMode(args.tap_mode),
      i2c_bus=args.i2c_bus,
      i2c_addr=int(args.deser_addr, 16),
    )

  sources = build_bridge_sources(args.mode)
  svc = TapBoxService(
    sources=sources,
    target_host=args.target_ip,
    target_port=args.port,
    fps=args.fps,
  )
  svc.run(max_ticks=args.ticks)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
