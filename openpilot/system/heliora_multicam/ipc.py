"""Helpers to pack/unpack HMP1 perception on the cereal Data field."""
from __future__ import annotations

from tools.heliora_tapbox.protocol import (
  PerceptionPacket,
  ProtocolError,
  decode_perception_packet,
  encode_perception_packet,
)


def perception_to_bytes(pkt: PerceptionPacket) -> bytes:
  return encode_perception_packet(pkt)


def perception_from_bytes(raw: bytes | memoryview | None) -> PerceptionPacket | None:
  if not raw:
    return None
  try:
    pkt, _ = decode_perception_packet(bytes(raw))
    return pkt
  except (ProtocolError, TypeError, ValueError):
    return None
