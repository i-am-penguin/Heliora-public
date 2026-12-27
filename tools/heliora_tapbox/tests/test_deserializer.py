"""CI tests for the mock FPD-Link deserializer, I2C modes, and tap-box bridge."""
from __future__ import annotations

import pytest

from openpilot.system.heliora_multicam.daemon import MultiCamReceiver
from tools.heliora_tapbox.cameras import TeslaCameraId
from tools.heliora_tapbox.deserializer import (
  BCC_CONFIG_I2C_PASS_THROUGH,
  REG_BCC_CONFIG,
  REG_FPD3_PORT_SEL,
  DeserializerConfig,
  DeserializerError,
  DeserializerModel,
  FpdLinkDeserializer,
  TapMode,
  identify_serializer,
)
from tools.heliora_tapbox.jetson_capture import build_bridge_sources, gstreamer_pipeline
from tools.heliora_tapbox.mock_deserializer import (
  MOCK_SER_ID_UB953,
  MOCK_SER_ID_UB971,
  MockI2CBus,
  build_mock_rig,
)
from tools.heliora_tapbox.protocol import decode_frame_packet, decode_perception_packet
from tools.heliora_tapbox.service import TapBoxService


def test_identify_serializer_families():
  assert "UB971" in identify_serializer(MOCK_SER_ID_UB971)
  assert "UB953" in identify_serializer(MOCK_SER_ID_UB953)
  assert identify_serializer(0) == "unread / backchannel disabled"


def test_in_car_rx_only_disables_passthrough_and_poc():
  bus = MockI2CBus()
  deser = FpdLinkDeserializer(bus, DeserializerConfig(tap_mode=TapMode.IN_CAR_RX_ONLY))
  result = deser.initialize()
  assert result.i2c_passthrough is False
  assert result.backchannel_tx is False
  assert result.poc_sourced is False
  assert all(p.locked for p in result.ports)
  # Serializer ID stays unread while pass-through is off.
  assert all(p.serializer_id is None for p in result.ports)
  for port in range(4):
    bus.write_u8(0x3D, REG_FPD3_PORT_SEL, (port << 4) | (1 << port))
    bcc = bus.read_u8(0x3D, REG_BCC_CONFIG)
    assert (bcc & BCC_CONFIG_I2C_PASS_THROUGH) == 0


def test_bench_host_reads_serializer_id():
  bus = MockI2CBus(serializer_id=MOCK_SER_ID_UB971)
  deser = FpdLinkDeserializer(
    bus,
    DeserializerConfig(tap_mode=TapMode.BENCH_HOST, model=DeserializerModel.DS90UB9702),
  )
  result = deser.initialize()
  assert result.i2c_passthrough is True
  assert result.backchannel_tx is True
  assert all(p.locked for p in result.ports)
  assert all(p.serializer_id == MOCK_SER_ID_UB971 for p in result.ports)


def test_in_car_mode_rejects_poc_enable():
  bus = MockI2CBus()
  deser = FpdLinkDeserializer(
    bus,
    DeserializerConfig(tap_mode=TapMode.IN_CAR_RX_ONLY, poc_enable=True),
  )
  with pytest.raises(DeserializerError, match="PoC"):
    deser.initialize()


def test_probe_nacks_missing_chip():
  bus = MockI2CBus(addr=0x3D)
  deser = FpdLinkDeserializer(bus, DeserializerConfig(i2c_addr=0x30))
  with pytest.raises(OSError, match="NACK"):
    deser.probe()


def test_mock_bridge_streams_hmc1_to_daemon():
  rig = build_mock_rig(tap_mode=TapMode.IN_CAR_RX_ONLY)
  wire = bytearray()
  svc = TapBoxService(sources=rig.sources, transport_sink=wire.extend)
  sent = svc.step()
  assert sent == 5  # 4 frames + 1 perception
  rx = MultiCamReceiver()
  frames, percs = rx.feed_bytes(bytes(wire))
  assert len(frames) == 4
  assert len(percs) == 1
  cam_ids = {f.cam_id for f in frames}
  assert cam_ids == {
    int(TeslaCameraId.REPEATER_LEFT),
    int(TeslaCameraId.REPEATER_RIGHT),
    int(TeslaCameraId.PILLAR_LEFT),
    int(TeslaCameraId.PILLAR_RIGHT),
  }
  # Round-trip one packet independently of the daemon parser.
  offset = 0
  raw = bytes(wire)
  for _ in range(4):
    pkt, consumed = decode_frame_packet(raw[offset:])
    assert pkt.width == 640
    offset += consumed
  perc, consumed = decode_perception_packet(raw[offset:])
  assert consumed > 0
  assert perc.seq_id >= 1


def test_mock_source_returns_none_when_unlocked():
  rig = build_mock_rig()
  src = rig.sources[TeslaCameraId.REPEATER_LEFT]
  # Force unlock by clearing RX_PORT_CTL.
  rig.bus.write_u8(0x3D, 0x0C, 0x00)
  assert src.read_frame() is None


def test_gstreamer_pipeline_uses_native_and_stream_sizes():
  pipe = gstreamer_pipeline("/dev/video0", 2896, 1876, 640, 400)
  assert "nvvidconv" in pipe
  assert "width=2896" in pipe
  assert "width=640" in pipe


def test_build_bridge_sources_mock_has_four_side_cameras():
  sources = build_bridge_sources("mock")
  assert set(sources) == {
    TeslaCameraId.REPEATER_LEFT,
    TeslaCameraId.REPEATER_RIGHT,
    TeslaCameraId.PILLAR_LEFT,
    TeslaCameraId.PILLAR_RIGHT,
  }
  frame = sources[TeslaCameraId.REPEATER_LEFT].read_frame()
  assert frame is not None
  assert frame.width == 640
  assert frame.height == 400
