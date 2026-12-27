"""I2C backends for deserializer bring-up: Linux /dev/i2c-N and an in-memory mock."""
from __future__ import annotations

from pathlib import Path


class LinuxI2CBackend:
  """Minimal SMBus backend using the Linux i2c-dev ioctl interface."""

  I2C_SLAVE = 0x0703

  def __init__(self, bus_path: str = "/dev/i2c-2") -> None:
    self.bus_path = bus_path
    self._fd: int | None = None

  def open(self) -> None:
    import fcntl
    import os
    if not Path(self.bus_path).exists():
      raise FileNotFoundError(self.bus_path)
    self._fd = os.open(self.bus_path, os.O_RDWR)
    self._fcntl = fcntl

  def close(self) -> None:
    import os
    if self._fd is not None:
      os.close(self._fd)
      self._fd = None

  def _set_slave(self, addr: int) -> None:
    if self._fd is None:
      self.open()
    assert self._fd is not None
    self._fcntl.ioctl(self._fd, self.I2C_SLAVE, addr)

  def read_u8(self, addr: int, reg: int) -> int:
    import os
    self._set_slave(addr)
    assert self._fd is not None
    os.write(self._fd, bytes([reg & 0xFF]))
    data = os.read(self._fd, 1)
    return data[0]

  def write_u8(self, addr: int, reg: int, value: int) -> None:
    import os
    self._set_slave(addr)
    assert self._fd is not None
    os.write(self._fd, bytes([reg & 0xFF, value & 0xFF]))
