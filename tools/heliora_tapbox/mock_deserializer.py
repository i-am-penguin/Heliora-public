"""
Mock DS90UB960 / DS90UB9702 for CI and laptop bring-up.

Simulates:
  - shared and paged RX-port registers
  - LOCK/PASS after initialize()
  - serializer ID visible only when I2C pass-through is enabled
  - synthetic V4L2-like frames for the capture-to-tap-box bridge
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time

from tools.heliora_tapbox.cameras import MODEL_Y_JUNIPER_HW4_CAMERAS, TeslaCameraConfig, TeslaCameraId
from tools.heliora_tapbox.capture import CameraSource, CapturedFrame
from tools.heliora_tapbox.deserializer import (
  BCC_CONFIG_I2C_PASS_THROUGH,
  DEFAULT_DESER_ADDR,
  REG_BCC_CONFIG,
  REG_CSI_CTL,
  REG_DEVICE_STS,
  REG_FPD3_PORT_SEL,
  REG_I2C_DEV_ID,
  REG_RESET,
  REG_RX_PORT_CTL,
  REG_RX_PORT_STS1,
  REG_SER_ALIAS_ID,
  REG_SER_ID,
  RX_PORT_STS1_LOCK,
  RX_PORT_STS1_PASS,
  DeserializerConfig,
  DeserializerModel,
  FpdLinkDeserializer,
  TapMode,
)
from tools.heliora_tapbox.protocol import PixelFormat


# Chip-id values returned in REG_I2C_DEV_ID (7-bit address stored in bits [7:1]).
MOCK_CHIP_ID_UB960 = DEFAULT_DESER_ADDR << 1
MOCK_CHIP_ID_UB9702 = DEFAULT_DESER_ADDR << 1

# Bench serializer IDs the mock reports when pass-through is on.
MOCK_SER_ID_UB971 = 0x32 << 1
MOCK_SER_ID_UB953 = 0x30 << 1


@dataclass
class _PortRegs:
  bcc_config: int = 0
  ser_id: int = MOCK_SER_ID_UB971
  ser_alias: int = 0
  locked: bool = False
  passed: bool = False


class MockI2CBus:
  """In-memory I2C slave that behaves like a quad FPD-Link deserializer."""

  def __init__(
    self,
    addr: int = DEFAULT_DESER_ADDR,
    model: DeserializerModel = DeserializerModel.DS90UB9702,
    serializer_id: int = MOCK_SER_ID_UB971,
  ) -> None:
    self.addr = addr
    self.model = model
    self.shared: dict[int, int] = {
      REG_I2C_DEV_ID: (addr << 1) & 0xFF,
      REG_RESET: 0x00,
      REG_DEVICE_STS: 0x04,
      REG_RX_PORT_CTL: 0x00,
      REG_CSI_CTL: 0x00,
      REG_FPD3_PORT_SEL: 0x00,
    }
    self.ports = [_PortRegs(ser_id=serializer_id) for _ in range(4)]
    self.writes: list[tuple[int, int, int]] = []

  def _selected_port(self) -> int:
    sel = self.shared.get(REG_FPD3_PORT_SEL, 0)
    return (sel >> 4) & 0x03

  def read_u8(self, addr: int, reg: int) -> int:
    if addr != self.addr:
      raise OSError(f"NACK from 0x{addr:02x}")
    port = self.ports[self._selected_port()]
    if reg == REG_RX_PORT_STS1:
      sts = 0
      if port.locked:
        sts |= RX_PORT_STS1_LOCK
      if port.passed:
        sts |= RX_PORT_STS1_PASS
      return sts
    if reg == REG_BCC_CONFIG:
      return port.bcc_config
    if reg == REG_SER_ID:
      if port.bcc_config & BCC_CONFIG_I2C_PASS_THROUGH:
        return port.ser_id
      return 0x00
    if reg == REG_SER_ALIAS_ID:
      return port.ser_alias
    return self.shared.get(reg, 0x00)

  def write_u8(self, addr: int, reg: int, value: int) -> None:
    if addr != self.addr:
      raise OSError(f"NACK from 0x{addr:02x}")
    value &= 0xFF
    self.writes.append((addr, reg, value))
    port_idx = self._selected_port()
    port = self.ports[port_idx]
    if reg == REG_RESET:
      self.shared[reg] = 0x00
      for p in self.ports:
        p.locked = False
        p.passed = False
        p.bcc_config = 0
      return
    if reg == REG_FPD3_PORT_SEL:
      self.shared[reg] = value
      return
    if reg == REG_RX_PORT_CTL:
      self.shared[reg] = value
      for i, p in enumerate(self.ports):
        enabled = bool(value & (1 << i))
        p.locked = enabled
        p.passed = enabled
      return
    if reg == REG_BCC_CONFIG:
      port.bcc_config = value
      return
    if reg == REG_SER_ALIAS_ID:
      port.ser_alias = value
      return
    if reg == REG_CSI_CTL:
      self.shared[reg] = value
      return
    self.shared[reg] = value

  def lock_all_enabled(self) -> None:
    mask = self.shared.get(REG_RX_PORT_CTL, 0)
    for i, p in enumerate(self.ports):
      enabled = bool(mask & (1 << i))
      p.locked = enabled
      p.passed = enabled


@dataclass
class MockDeserializerRig:
  """Convenience wrapper: mock bus + deserializer + per-camera frame sources."""
  bus: MockI2CBus
  deser: FpdLinkDeserializer
  sources: dict[TeslaCameraId, CameraSource] = field(default_factory=dict)


class MockDeserializerSource(CameraSource):
  """Yields GRAY8 frames once the mock deserializer reports LOCK on this port."""

  def __init__(
    self,
    cfg: TeslaCameraConfig,
    bus: MockI2CBus,
    port: int,
    deser_addr: int = DEFAULT_DESER_ADDR,
  ) -> None:
    super().__init__(cfg)
    self.bus = bus
    self.port = port
    self.deser_addr = deser_addr

  def read_frame(self) -> CapturedFrame | None:
    self.bus.write_u8(self.deser_addr, REG_FPD3_PORT_SEL, (self.port << 4) | (1 << self.port))
    sts = self.bus.read_u8(self.deser_addr, REG_RX_PORT_STS1)
    if not (sts & RX_PORT_STS1_LOCK):
      return None
    w, h = self.cfg.stream_width, self.cfg.stream_height
    img = bytearray(w * h)
    # Distinct fill per camera so tests can tell streams apart.
    fill = 30 + (int(self.cfg.cam_id) * 17) % 180
    for i in range(len(img)):
      img[i] = fill
    bar = (self._frame_id * 5) % max(1, w - 8)
    row = 2 * w
    for x in range(bar, min(w, bar + 8)):
      img[row + x] = 255
    self._frame_id += 1
    return CapturedFrame(
      cam_id=int(self.cfg.cam_id),
      frame_id=self._frame_id,
      capture_ts_ns=time.monotonic_ns(),
      width=w,
      height=h,
      pixel_format=PixelFormat.GRAY8,
      data=bytes(img),
    )


# Default 4-camera mapping for one quad deserializer (priority side cameras).
QUAD_PORT_CAMERA_MAP: dict[int, TeslaCameraId] = {
  0: TeslaCameraId.REPEATER_LEFT,
  1: TeslaCameraId.REPEATER_RIGHT,
  2: TeslaCameraId.PILLAR_LEFT,
  3: TeslaCameraId.PILLAR_RIGHT,
}


def build_mock_rig(
  tap_mode: TapMode = TapMode.IN_CAR_RX_ONLY,
  model: DeserializerModel = DeserializerModel.DS90UB9702,
  serializer_id: int = MOCK_SER_ID_UB971,
) -> MockDeserializerRig:
  bus = MockI2CBus(model=model, serializer_id=serializer_id)
  cfg = DeserializerConfig(model=model, tap_mode=tap_mode)
  deser = FpdLinkDeserializer(bus, cfg)
  deser.initialize()
  sources: dict[TeslaCameraId, CameraSource] = {}
  for port, cam_id in QUAD_PORT_CAMERA_MAP.items():
    sources[cam_id] = MockDeserializerSource(
      MODEL_Y_JUNIPER_HW4_CAMERAS[cam_id], bus, port
    )
  return MockDeserializerRig(bus=bus, deser=deser, sources=sources)
