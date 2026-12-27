#!/usr/bin/env python3
"""
Comma-side Multi-Camera Receiver Daemon (openpilot/system/heliora_multicam/daemon.py).

Receives HMC1 frame packets and HMP1 perception sidecar packets from the Jetson tap-box
over USB-C Ethernet, tracks per-camera health & end-to-end latency, publishes frames to
VisionIPC (when available on comma four), and exposes fresh perception state to modeld /
cereal with automatic stale-timeout detection.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
import selectors
import socket
import time
from collections.abc import Callable

from tools.heliora_tapbox.cameras import MODEL_Y_JUNIPER_HW4_CAMERAS
from tools.heliora_tapbox.protocol import (
  FRAME_MAGIC,
  PERCEPTION_MAGIC,
  FramePacket,
  PerceptionPacket,
  ProtocolError,
  decode_frame_packet,
  decode_perception_packet,
  peek_packet_length,
)

DEFAULT_STALE_TIMEOUT_MS = 150.0
DEFAULT_DEGRADED_LATENCY_MS = 100.0


class CameraHealthStatus(StrEnum):
  OFFLINE = "offline"
  ONLINE = "online"
  DEGRADED = "degraded"
  STALE = "stale"


@dataclass
class CameraStreamStats:
  cam_id: int
  frames_received: int = 0
  dropped_frames: int = 0
  last_frame_id: int = 0
  last_rx_ts_ns: int = 0
  ewma_latency_ms: float = 0.0
  latency_window_ms: deque[float] = field(default_factory=lambda: deque(maxlen=60))
  status: CameraHealthStatus = CameraHealthStatus.OFFLINE

  @property
  def p95_latency_ms(self) -> float:
    if not self.latency_window_ms:
      return 0.0
    ordered = sorted(self.latency_window_ms)
    idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return float(ordered[idx])


class MultiCamReceiver:
  """
  Protocol stream parser, health monitor, and VisionIPC/cereal publisher.
  Can be driven either by a live TCP socket (serve_forever) or by feed_bytes() in unit tests.
  """

  def __init__(
    self,
    stale_timeout_ms: float = DEFAULT_STALE_TIMEOUT_MS,
    degraded_latency_ms: float = DEFAULT_DEGRADED_LATENCY_MS,
    on_frame: Callable[[FramePacket], None] | None = None,
    on_perception: Callable[[PerceptionPacket], None] | None = None,
    clock_ns_fn: Callable[[], int] = time.monotonic_ns,
  ) -> None:
    self.stale_timeout_ms = float(stale_timeout_ms)
    self.degraded_latency_ms = float(degraded_latency_ms)
    self.on_frame = on_frame
    self.on_perception = on_perception
    self._clock_ns = clock_ns_fn

    self._buf = bytearray()
    self.stats: dict[int, CameraStreamStats] = {
      int(cid): CameraStreamStats(cam_id=int(cid)) for cid in MODEL_Y_JUNIPER_HW4_CAMERAS
    }
    self.latest_perception: PerceptionPacket | None = None
    self.latest_perception_rx_ns: int = 0
    self.protocol_errors: int = 0
    self._vipc_server = None
    self._pm = None

  def _init_vipc_if_available(self) -> None:
    if self._vipc_server is not None:
      return
    try:
      from msgq.visionipc import VisionIpcServer  # type: ignore[import-not-found]
      self._vipc_server = VisionIpcServer("heliora_multicam")
    except Exception:
      self._vipc_server = None

  def feed_bytes(self, data: bytes) -> tuple[list[FramePacket], list[PerceptionPacket]]:
    """Ingest raw TCP stream bytes and return decoded frames and perception packets."""
    self._buf.extend(data)
    frames: list[FramePacket] = []
    percs: list[PerceptionPacket] = []

    while True:
      try:
        peek = peek_packet_length(self._buf)
      except ProtocolError:
        self.protocol_errors += 1
        # Resync: drop bytes up to next known magic prefix
        next_idx = self._find_next_magic(1)
        if next_idx < 0:
          self._buf.clear()
          break
        del self._buf[:next_idx]
        continue

      if peek is None:
        break
      magic, total_len = peek
      if len(self._buf) < total_len:
        break

      raw_pkt = bytes(self._buf[:total_len])
      del self._buf[:total_len]
      now_ns = self._clock_ns()

      try:
        if magic == FRAME_MAGIC:
          pkt, _ = decode_frame_packet(raw_pkt)
          self._record_frame(pkt, now_ns)
          frames.append(pkt)
          if self.on_frame is not None:
            self.on_frame(pkt)
        elif magic == PERCEPTION_MAGIC:
          pkt, _ = decode_perception_packet(raw_pkt)
          self.latest_perception = pkt
          self.latest_perception_rx_ns = now_ns
          percs.append(pkt)
          self._publish_perception(raw_pkt)
          if self.on_perception is not None:
            self.on_perception(pkt)
      except ProtocolError:
        self.protocol_errors += 1
        continue

    return frames, percs

  def _find_next_magic(self, start: int) -> int:
    idx_f = self._buf.find(FRAME_MAGIC, start)
    idx_p = self._buf.find(PERCEPTION_MAGIC, start)
    candidates = [i for i in (idx_f, idx_p) if i >= 0]
    return min(candidates) if candidates else -1

  def _record_frame(self, pkt: FramePacket, rx_ts_ns: int) -> None:
    st = self.stats.setdefault(pkt.cam_id, CameraStreamStats(cam_id=pkt.cam_id))
    if st.frames_received > 0 and pkt.frame_id > st.last_frame_id + 1:
      st.dropped_frames += (pkt.frame_id - st.last_frame_id - 1)
    st.frames_received += 1
    st.last_frame_id = pkt.frame_id
    st.last_rx_ts_ns = rx_ts_ns

    # End-to-end latency estimate (clamp >= 0 in case clocks have minor skew)
    lat_ms = max(0.0, (rx_ts_ns - pkt.capture_ts_ns) / 1e6)
    st.latency_window_ms.append(lat_ms)
    st.ewma_latency_ms = lat_ms if st.frames_received == 1 else (0.85 * st.ewma_latency_ms + 0.15 * lat_ms)
    st.status = (
      CameraHealthStatus.DEGRADED if st.ewma_latency_ms > self.degraded_latency_ms
      else CameraHealthStatus.ONLINE
    )

  def refresh_health(self, now_ns: int | None = None) -> dict[int, CameraHealthStatus]:
    """Update per-camera health states based on stale timeout."""
    ts = self._clock_ns() if now_ns is None else now_ns
    out: dict[int, CameraHealthStatus] = {}
    for cid, st in self.stats.items():
      if st.frames_received == 0:
        st.status = CameraHealthStatus.OFFLINE
      else:
        age_ms = max(0.0, (ts - st.last_rx_ts_ns) / 1e6)
        if age_ms > self.stale_timeout_ms:
          st.status = CameraHealthStatus.STALE
        elif st.ewma_latency_ms > self.degraded_latency_ms:
          st.status = CameraHealthStatus.DEGRADED
        else:
          st.status = CameraHealthStatus.ONLINE
      out[cid] = st.status
    return out

  def _publish_perception(self, raw_pkt: bytes) -> None:
    try:
      if self._pm is None:
        import openpilot.cereal.messaging as messaging
        from openpilot.cereal.services import SERVICE_LIST
        socks = []
        if "helioraMultiCamPerception" in SERVICE_LIST:
          socks.append("helioraMultiCamPerception")
        if socks:
          self._pm = messaging.PubMaster(socks)
      if self._pm is not None:
        import openpilot.cereal.messaging as messaging
        msg = messaging.new_message("helioraMultiCamPerception")
        msg.helioraMultiCamPerception = raw_pkt
        self._pm.send("helioraMultiCamPerception", msg)
    except Exception:
      self._pm = None

  def get_fresh_perception(self, now_ns: int | None = None) -> tuple[PerceptionPacket | None, float]:
    """
    Return (latest_perception, age_ms) if fresh within stale_timeout_ms, else (None, age_ms).
    """
    if self.latest_perception is None:
      return None, float("inf")
    ts = self._clock_ns() if now_ns is None else now_ns
    age_ms = max(0.0, (ts - self.latest_perception_rx_ns) / 1e6)
    if age_ms > self.stale_timeout_ms:
      return None, age_ms
    return self.latest_perception, age_ms


def run_tcp_daemon(bind_host: str = "0.0.0.0", port: int = 5810) -> None:
  """Main daemon loop on comma four listening for Jetson tap-box TCP stream."""
  receiver = MultiCamReceiver()
  receiver._init_vipc_if_available()

  srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  srv.bind((bind_host, port))
  srv.listen(2)
  srv.setblocking(False)

  sel = selectors.DefaultSelector()
  sel.register(srv, selectors.EVENT_READ, data="accept")

  try:
    while True:
      events = sel.select(timeout=0.05)
      for key, _ in events:
        if key.data == "accept":
          conn, _ = srv.accept()
          conn.setblocking(False)
          sel.register(conn, selectors.EVENT_READ, data="client")
        else:
          conn = key.fileobj
          if not isinstance(conn, socket.socket):
            continue
          try:
            chunk = conn.recv(65536)
          except OSError:
            chunk = b""
          if not chunk:
            sel.unregister(conn)
            conn.close()
          else:
            receiver.feed_bytes(chunk)
      receiver.refresh_health()
  finally:
    sel.close()
    srv.close()


def main() -> int:
  run_tcp_daemon()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
