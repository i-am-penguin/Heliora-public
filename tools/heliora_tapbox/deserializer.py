"""
TI DS90UB960-Q1 / DS90UB9702-Q1 deserializer control for the Heliora tap-box.

Two operating modes:
  - IN_CAR_RX_ONLY: lock onto the already-running Tesla forward channel. Backchannel
    TX and I2C pass-through stay disabled so Tesla's HW4 computer remains the only
    master on the coax.
  - BENCH_HOST: the tap-box is the only deserializer (used-repeater bring-up). I2C
    pass-through to the camera serializer is enabled so the serializer ID register
    can be read.

Register addresses follow the Linux ds90ub960 driver (drivers/media/i2c/ds90ub960.c)
and the kernel DT binding Documentation/devicetree/bindings/media/i2c/ti,ds90ub960.yaml.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol


# Shared UB960 / UB9702 registers
REG_I2C_DEV_ID = 0x00
REG_RESET = 0x01
REG_DEVICE_STS = 0x04
REG_RX_PORT_CTL = 0x0C
REG_FWD_CTL1 = 0x20
REG_CSI_CTL = 0x33
REG_FPD3_PORT_SEL = 0x4C
REG_RX_PORT_STS1 = 0x4D
REG_BCC_CONFIG = 0x58
REG_SER_ID = 0x5B
REG_SER_ALIAS_ID = 0x5C
REG_PORT_CONFIG = 0x6D

RESET_DIGITAL_RESET0 = 1 << 0
RESET_DIGITAL_RESET1 = 1 << 1

RX_PORT_STS1_LOCK = 1 << 0
RX_PORT_STS1_PASS = 1 << 1

BCC_CONFIG_I2C_PASS_THROUGH = 1 << 6
BCC_CONFIG_AUTO_ACK_ALL = 1 << 5
BCC_CONFIG_BC_ALWAYS_ON = 1 << 4

CSI_CTL_CSI_ENABLE = 1 << 0
CSI_CTL_CSI_CONTS_CLOCK = 1 << 1

# RX port enable bits in RX_PORT_CTL
RX_PORT_CTL_EN = (1 << 0, 1 << 1, 1 << 2, 1 << 3)

# Expected 7-bit I2C addresses (strap-dependent; EVM default is often 0x3D)
DEFAULT_DESER_ADDR = 0x3D

# Serializer ID register values after a successful remote read (upper 7 bits = 7-bit addr)
# These are the power-on defaults from TI datasheets, shifted as stored in SER_ID.
SER_ID_UB953 = 0x30 << 1   # DS90UB953-Q1 default 7-bit 0x30
SER_ID_UB953A = 0x30 << 1
SER_ID_UB971 = 0x32 << 1   # DS90UB971-Q1 typical strap; confirm on the used camera
SER_ID_MAX96717 = 0x40 << 1  # ADI GMSL2 serializer default; not expected on Tesla


class DeserializerModel(str, Enum):
  DS90UB960 = "ds90ub960"
  DS90UB9702 = "ds90ub9702"


class LinkMode(str, Enum):
  FPD_LINK_III = "fpd3"
  FPD_LINK_IV = "fpd4"


class TapMode(str, Enum):
  IN_CAR_RX_ONLY = "in_car_rx_only"
  BENCH_HOST = "bench_host"


class I2CBackend(Protocol):
  def read_u8(self, addr: int, reg: int) -> int: ...
  def write_u8(self, addr: int, reg: int, value: int) -> None: ...


@dataclass(frozen=True)
class PortStatus:
  port: int
  locked: bool
  passed: bool
  raw_sts1: int
  serializer_id: int | None = None


@dataclass
class DeserializerConfig:
  model: DeserializerModel = DeserializerModel.DS90UB9702
  i2c_addr: int = DEFAULT_DESER_ADDR
  tap_mode: TapMode = TapMode.IN_CAR_RX_ONLY
  link_mode: LinkMode = LinkMode.FPD_LINK_IV
  enabled_ports: tuple[int, ...] = (0, 1, 2, 3)
  rx_mode_csi2_sync: int = 3  # ti,rx-mode CSI2 SYNC
  poc_enable: bool = False    # never source PoC into a live Tesla coax


@dataclass
class InitResult:
  model: DeserializerModel
  tap_mode: TapMode
  ports: tuple[PortStatus, ...]
  i2c_passthrough: bool
  backchannel_tx: bool
  poc_sourced: bool
  notes: tuple[str, ...] = field(default_factory=tuple)


class DeserializerError(RuntimeError):
  pass


def _select_rx_port(bus: I2CBackend, addr: int, port: int) -> None:
  if port < 0 or port > 3:
    raise DeserializerError(f"RX port out of range: {port}")
  # FPD3_PORT_SEL: bits [5:4] select the RX port for subsequent paged registers;
  # bits [3:0] are write enables for ports 0-3 (Linux driver convention).
  bus.write_u8(addr, REG_FPD3_PORT_SEL, (port << 4) | (1 << port))


def identify_serializer(ser_id_reg: int) -> str:
  """Map a SER_ID register read to a candidate serializer family."""
  addr7 = (ser_id_reg >> 1) & 0x7F
  if addr7 in (0x30, 0x31):
    return "TI DS90UB953-Q1 (FPD-Link III, 4.16 Gbps)"
  if addr7 in (0x32, 0x33, 0x34, 0x35):
    return "TI DS90UB971-Q1 (FPD-Link IV, 7.55 Gbps) — confirm package marking"
  if addr7 in (0x40, 0x42, 0x44):
    return "ADI MAX96717-class GMSL2 (unexpected on Tesla HW4)"
  if ser_id_reg == 0:
    return "unread / backchannel disabled"
  return f"unknown serializer id 0x{ser_id_reg:02x} (7-bit 0x{addr7:02x})"


class FpdLinkDeserializer:
  """Userspace bring-up helper. Kernel ds90ub960 remains the preferred capture path."""

  def __init__(self, bus: I2CBackend, cfg: DeserializerConfig | None = None) -> None:
    self.bus = bus
    self.cfg = cfg or DeserializerConfig()

  def read(self, reg: int) -> int:
    return self.bus.read_u8(self.cfg.i2c_addr, reg) & 0xFF

  def write(self, reg: int, value: int) -> None:
    self.bus.write_u8(self.cfg.i2c_addr, reg, value & 0xFF)

  def update_bits(self, reg: int, mask: int, value: int) -> None:
    current = self.read(reg)
    self.write(reg, (current & ~mask) | (value & mask))

  def probe(self) -> int:
    chip_id = self.read(REG_I2C_DEV_ID)
    if chip_id == 0x00 or chip_id == 0xFF:
      raise DeserializerError(
        f"No deserializer at I2C 0x{self.cfg.i2c_addr:02x} (id=0x{chip_id:02x})"
      )
    return chip_id

  def digital_reset(self) -> None:
    self.write(REG_RESET, RESET_DIGITAL_RESET0 | RESET_DIGITAL_RESET1)

  def set_rx_ports_enabled(self, ports: tuple[int, ...]) -> None:
    mask = 0
    for p in ports:
      mask |= RX_PORT_CTL_EN[p]
    self.write(REG_RX_PORT_CTL, mask)

  def configure_port_rx_only(self, port: int) -> None:
    """Select a port and disable backchannel TX + I2C pass-through."""
    _select_rx_port(self.bus, self.cfg.i2c_addr, port)
    bcc = self.read(REG_BCC_CONFIG)
    bcc &= ~(BCC_CONFIG_I2C_PASS_THROUGH | BCC_CONFIG_AUTO_ACK_ALL | BCC_CONFIG_BC_ALWAYS_ON)
    self.write(REG_BCC_CONFIG, bcc)

  def configure_port_bench_host(self, port: int, ser_alias: int) -> None:
    """Enable I2C pass-through so the bench host can read the camera serializer."""
    _select_rx_port(self.bus, self.cfg.i2c_addr, port)
    bcc = self.read(REG_BCC_CONFIG)
    bcc |= BCC_CONFIG_I2C_PASS_THROUGH
    self.write(REG_BCC_CONFIG, bcc)
    # Alias the remote serializer onto the local I2C bus (7-bit addr in bits [7:1]).
    self.write(REG_SER_ALIAS_ID, (ser_alias & 0x7F) << 1)

  def read_port_status(self, port: int, read_serializer: bool = False) -> PortStatus:
    _select_rx_port(self.bus, self.cfg.i2c_addr, port)
    sts = self.read(REG_RX_PORT_STS1)
    ser_id = None
    if read_serializer and (sts & RX_PORT_STS1_LOCK):
      ser_id = self.read(REG_SER_ID)
    return PortStatus(
      port=port,
      locked=bool(sts & RX_PORT_STS1_LOCK),
      passed=bool(sts & RX_PORT_STS1_PASS),
      raw_sts1=sts,
      serializer_id=ser_id,
    )

  def enable_csi_tx(self) -> None:
    self.update_bits(REG_CSI_CTL, CSI_CTL_CSI_ENABLE | CSI_CTL_CSI_CONTS_CLOCK,
                     CSI_CTL_CSI_ENABLE | CSI_CTL_CSI_CONTS_CLOCK)

  def initialize(self) -> InitResult:
    notes: list[str] = []
    self.probe()
    self.digital_reset()
    self.set_rx_ports_enabled(self.cfg.enabled_ports)

    passthrough = self.cfg.tap_mode == TapMode.BENCH_HOST
    backchannel = passthrough
    if self.cfg.tap_mode == TapMode.IN_CAR_RX_ONLY:
      if self.cfg.poc_enable:
        raise DeserializerError("PoC sourcing is forbidden in IN_CAR_RX_ONLY mode")
      for port in self.cfg.enabled_ports:
        self.configure_port_rx_only(port)
      notes.append("Backchannel TX and I2C pass-through disabled (RX snoop).")
      notes.append("Tesla HW4 remains the PoC source and I2C master.")
    else:
      for i, port in enumerate(self.cfg.enabled_ports):
        self.configure_port_bench_host(port, ser_alias=0x44 + i)
      notes.append("Bench-host mode: I2C pass-through enabled for serializer ID.")
      notes.append("Use only with a loose camera powered by a current-limited 16 V supply.")

    self.enable_csi_tx()
    ports = tuple(
      self.read_port_status(p, read_serializer=passthrough) for p in self.cfg.enabled_ports
    )
    return InitResult(
      model=self.cfg.model,
      tap_mode=self.cfg.tap_mode,
      ports=ports,
      i2c_passthrough=passthrough,
      backchannel_tx=backchannel,
      poc_sourced=bool(self.cfg.poc_enable and passthrough),
      notes=tuple(notes),
    )
