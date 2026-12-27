"""
Low-latency binary wire protocol between Jetson Tap-Box and comma four over USB-C Ethernet.

Two packet types share a common 4-byte magic prefix:
  1. HMC1 (FramePacket): compressed or raw camera frame with capture/send timestamps + CRC32.
  2. HMP1 (PerceptionPacket): compact JSON-over-binary sidecar carrying Jetson-computed
     side/rear vehicle tracks, wheel-level lane markings, and per-camera health/latency
     (~1.2 KB per 20 Hz tick -> <200 kbps, sub-millisecond serialization).

Transport:
  - Length-prefixed TCP stream (recommended over USB-C 1GbE/2.5GbE for zero packet loss
    with TCP_NODELAY) OR UDP datagrams (for perception sidecar / small JPEG frames).
  - Pure Python stdlib (struct, zlib, json) so both Jetson and comma four decode with
    zero extra dependencies.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import IntEnum
import json
import struct
import zlib

FRAME_MAGIC = b"HMC1"
PERCEPTION_MAGIC = b"HMP1"
PROTOCOL_VERSION = 1

_FRAME_HDR_PREFIX = struct.Struct("<4sBBBBIQQHHII")
_FRAME_HDR_FULL = struct.Struct("<4sBBBBIQQHHIII")
FRAME_HEADER_SIZE = _FRAME_HDR_FULL.size  # 44 bytes

_PERC_HDR = struct.Struct("<4sBBHIQII")
PERCEPTION_HEADER_SIZE = _PERC_HDR.size  # 28 bytes

MAX_FRAME_PAYLOAD_BYTES = 4 * 1024 * 1024  # 4 MiB safety cap
MAX_PERCEPTION_PAYLOAD_BYTES = 64 * 1024   # 64 KiB safety cap


class PixelFormat(IntEnum):
  NV12 = 0
  JPEG = 1
  H264_ANNEXB = 2
  GRAY8 = 3
  RGB24 = 4


class ProtocolError(ValueError):
  """Raised when a packet fails magic, version, length, or CRC validation."""


@dataclass(frozen=True)
class FramePacket:
  cam_id: int
  pixel_format: PixelFormat
  frame_id: int
  capture_ts_ns: int
  send_ts_ns: int
  width: int
  height: int
  payload: bytes
  flags: int = 0


@dataclass(frozen=True)
class SideVehicleTrack:
  """Vehicle detected in adjacent left/right lane or rear approach zone."""
  track_id: int
  side: str                   # "left" | "right" | "rear_left" | "rear_right" | "rear_center"
  lateral_gap_m: float        # Clear lateral gap from ego body side to vehicle side (m, >= 0)
  longitudinal_m: float       # Relative X from ego rear axle (+ahead, -behind)
  closing_speed_mps: float    # Positive = approaching ego longitudinally
  lateral_closing_mps: float  # Positive = moving closer to ego laterally
  confidence: float           # [0, 1]
  source_cam_id: int
  cls_name: str = "vehicle"   # vehicle | motorcycle | pedestrian
  x_m: float = 0.0            # ISO 8855 +forward (same as longitudinal_m)
  y_m: float = 0.0            # ISO 8855 +left
  vx_mps: float = 0.0         # ISO +forward relative velocity
  vy_mps: float = 0.0         # ISO +left relative velocity


@dataclass(frozen=True)
class SideLaneObservation:
  """Wheel-level lane marking measurement from repeater/pillar cameras (openpilot sign: y<0 left, y>0 right)."""
  left_lane_y_m: float | None = None
  left_lane_conf: float = 0.0
  right_lane_y_m: float | None = None
  right_lane_conf: float = 0.0
  lane_width_m: float | None = None
  source_cam_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class CameraHealthSummary:
  cam_id: int
  fps: float
  latency_ms: float
  dropped_frames: int
  online: bool


@dataclass(frozen=True)
class PerceptionPacket:
  seq_id: int
  capture_ts_ns: int
  vehicles: tuple[SideVehicleTrack, ...] = ()
  lanes: SideLaneObservation = field(default_factory=SideLaneObservation)
  camera_health: tuple[CameraHealthSummary, ...] = ()
  tapbox_temp_c: float = 0.0
  model_name: str = "rtdetr_r18_ufldv2"


def encode_frame_packet(pkt: FramePacket) -> bytes:
  if len(pkt.payload) > MAX_FRAME_PAYLOAD_BYTES:
    raise ProtocolError(f"Frame payload too large: {len(pkt.payload)} bytes")
  payload_crc = zlib.crc32(pkt.payload) & 0xFFFFFFFF
  prefix = _FRAME_HDR_PREFIX.pack(
    FRAME_MAGIC,
    PROTOCOL_VERSION,
    int(pkt.cam_id),
    int(pkt.pixel_format),
    int(pkt.flags),
    int(pkt.frame_id),
    int(pkt.capture_ts_ns),
    int(pkt.send_ts_ns),
    int(pkt.width),
    int(pkt.height),
    len(pkt.payload),
    payload_crc,
  )
  hdr_crc = zlib.crc32(prefix) & 0xFFFFFFFF
  return prefix + struct.pack("<I", hdr_crc) + pkt.payload


def decode_frame_packet(data: bytes | memoryview) -> tuple[FramePacket, int]:
  """Decode one FramePacket from buffer. Returns (packet, bytes_consumed)."""
  mv = memoryview(data)
  if len(mv) < FRAME_HEADER_SIZE:
    raise ProtocolError(f"Truncated frame header: {len(mv)} < {FRAME_HEADER_SIZE}")
  (
    magic, version, cam_id, pix_fmt, flags, frame_id,
    capture_ts_ns, send_ts_ns, width, height, payload_len, payload_crc, hdr_crc,
  ) = _FRAME_HDR_FULL.unpack_from(mv, 0)

  if magic != FRAME_MAGIC:
    raise ProtocolError(f"Bad frame magic: {magic!r}")
  if version != PROTOCOL_VERSION:
    raise ProtocolError(f"Unsupported protocol version: {version}")
  expected_hdr_crc = zlib.crc32(mv[:FRAME_HEADER_SIZE - 4]) & 0xFFFFFFFF
  if hdr_crc != expected_hdr_crc:
    raise ProtocolError(f"Frame header CRC mismatch: {hdr_crc:#x} != {expected_hdr_crc:#x}")
  if payload_len > MAX_FRAME_PAYLOAD_BYTES:
    raise ProtocolError(f"Frame payload exceeds cap: {payload_len}")
  total = FRAME_HEADER_SIZE + payload_len
  if len(mv) < total:
    raise ProtocolError(f"Truncated frame payload: {len(mv)} < {total}")

  payload = bytes(mv[FRAME_HEADER_SIZE:total])
  actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
  if actual_crc != payload_crc:
    raise ProtocolError(f"Frame payload CRC mismatch: {actual_crc:#x} != {payload_crc:#x}")

  try:
    fmt = PixelFormat(pix_fmt)
  except ValueError as exc:
    raise ProtocolError(f"Unknown pixel format: {pix_fmt}") from exc

  return (
    FramePacket(
      cam_id=cam_id,
      pixel_format=fmt,
      frame_id=frame_id,
      capture_ts_ns=capture_ts_ns,
      send_ts_ns=send_ts_ns,
      width=width,
      height=height,
      payload=payload,
      flags=flags,
    ),
    total,
  )


def encode_perception_packet(pkt: PerceptionPacket) -> bytes:
  body = {
    "vehicles": [asdict(v) for v in pkt.vehicles],
    "lanes": {
      "left_lane_y_m": pkt.lanes.left_lane_y_m,
      "left_lane_conf": pkt.lanes.left_lane_conf,
      "right_lane_y_m": pkt.lanes.right_lane_y_m,
      "right_lane_conf": pkt.lanes.right_lane_conf,
      "lane_width_m": pkt.lanes.lane_width_m,
      "source_cam_ids": list(pkt.lanes.source_cam_ids),
    },
    "camera_health": [asdict(h) for h in pkt.camera_health],
    "tapbox_temp_c": pkt.tapbox_temp_c,
    "model_name": pkt.model_name,
  }
  payload = json.dumps(body, separators=(",", ":")).encode("utf-8")
  if len(payload) > MAX_PERCEPTION_PAYLOAD_BYTES:
    raise ProtocolError(f"Perception payload too large: {len(payload)}")
  crc = zlib.crc32(payload) & 0xFFFFFFFF
  hdr = _PERC_HDR.pack(
    PERCEPTION_MAGIC,
    PROTOCOL_VERSION,
    0,
    0,
    int(pkt.seq_id),
    int(pkt.capture_ts_ns),
    len(payload),
    crc,
  )
  return hdr + payload


def decode_perception_packet(data: bytes | memoryview) -> tuple[PerceptionPacket, int]:
  mv = memoryview(data)
  if len(mv) < PERCEPTION_HEADER_SIZE:
    raise ProtocolError(f"Truncated perception header: {len(mv)} < {PERCEPTION_HEADER_SIZE}")
  magic, version, _flags, _res, seq_id, capture_ts_ns, payload_len, payload_crc = _PERC_HDR.unpack_from(mv, 0)
  if magic != PERCEPTION_MAGIC:
    raise ProtocolError(f"Bad perception magic: {magic!r}")
  if version != PROTOCOL_VERSION:
    raise ProtocolError(f"Unsupported protocol version: {version}")
  if payload_len > MAX_PERCEPTION_PAYLOAD_BYTES:
    raise ProtocolError(f"Perception payload exceeds cap: {payload_len}")
  total = PERCEPTION_HEADER_SIZE + payload_len
  if len(mv) < total:
    raise ProtocolError(f"Truncated perception payload: {len(mv)} < {total}")

  payload = bytes(mv[PERCEPTION_HEADER_SIZE:total])
  actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
  if actual_crc != payload_crc:
    raise ProtocolError(f"Perception payload CRC mismatch: {actual_crc:#x} != {payload_crc:#x}")

  try:
    obj = json.loads(payload.decode("utf-8"))
  except Exception as exc:
    raise ProtocolError(f"Malformed perception JSON: {exc}") from exc

  from dataclasses import fields as _dc_fields
  _track_keys = {f.name for f in _dc_fields(SideVehicleTrack)}
  vehicles = tuple(
    SideVehicleTrack(**{k: val for k, val in v.items() if k in _track_keys})
    for v in obj.get("vehicles", ())
  )
  lanes_raw = obj.get("lanes", {})
  lanes = SideLaneObservation(
    left_lane_y_m=lanes_raw.get("left_lane_y_m"),
    left_lane_conf=float(lanes_raw.get("left_lane_conf", 0.0)),
    right_lane_y_m=lanes_raw.get("right_lane_y_m"),
    right_lane_conf=float(lanes_raw.get("right_lane_conf", 0.0)),
    lane_width_m=lanes_raw.get("lane_width_m"),
    source_cam_ids=tuple(int(c) for c in lanes_raw.get("source_cam_ids", ())),
  )
  health = tuple(CameraHealthSummary(**h) for h in obj.get("camera_health", ()))
  return (
    PerceptionPacket(
      seq_id=seq_id,
      capture_ts_ns=capture_ts_ns,
      vehicles=vehicles,
      lanes=lanes,
      camera_health=health,
      tapbox_temp_c=float(obj.get("tapbox_temp_c", 0.0)),
      model_name=str(obj.get("model_name", "unknown")),
    ),
    total,
  )


def peek_packet_length(buf: bytes | bytearray | memoryview) -> tuple[bytes, int] | None:
  """
  Inspect a TCP stream buffer and return (magic, total_packet_bytes) if enough
  header bytes are buffered, or None if more bytes are needed.
  Raises ProtocolError on unknown magic or oversized length.
  """
  if len(buf) < 4:
    return None
  magic = bytes(buf[:4])
  if magic == FRAME_MAGIC:
    if len(buf) < FRAME_HEADER_SIZE:
      return None
    _, _, _, _, _, _, _, _, _, _, payload_len, _, _ = _FRAME_HDR_FULL.unpack_from(buf, 0)
    if payload_len > MAX_FRAME_PAYLOAD_BYTES:
      raise ProtocolError(f"Oversized frame packet: {payload_len}")
    return magic, FRAME_HEADER_SIZE + payload_len
  if magic == PERCEPTION_MAGIC:
    if len(buf) < PERCEPTION_HEADER_SIZE:
      return None
    _, _, _, _, _, _, payload_len, _ = _PERC_HDR.unpack_from(buf, 0)
    if payload_len > MAX_PERCEPTION_PAYLOAD_BYTES:
      raise ProtocolError(f"Oversized perception packet: {payload_len}")
    return magic, PERCEPTION_HEADER_SIZE + payload_len
  raise ProtocolError(f"Unknown stream magic: {magic!r}")
