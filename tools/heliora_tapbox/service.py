#!/usr/bin/env python3
"""
Heliora Jetson Tap-Box Streaming Service.

Captures N Tesla HW4 camera feeds (V4L2, video file, or synthetic test pattern),
timestamps each frame, optionally runs Jetson-side side/rear perception, and streams
HMC1 frame packets + HMP1 perception packets to the comma four over USB-C Ethernet.
"""
from __future__ import annotations

import argparse
import socket
import time
from collections.abc import Callable, Iterable, Mapping

from tools.heliora_tapbox.cameras import (
  LIVE_DRIVING_PRIORITY_CAMERAS,
  MODEL_Y_JUNIPER_HW4_CAMERAS,
  TeslaCameraId,
)
from tools.heliora_tapbox.capture import (
  CameraSource,
  CapturedFrame,
  SyntheticPatternSource,
  V4L2Source,
  VideoFileSource,
)
from tools.heliora_tapbox.protocol import (
  CameraHealthSummary,
  FramePacket,
  PerceptionPacket,
  SideLaneObservation,
  encode_frame_packet,
  encode_perception_packet,
)


class TapBoxService:
  """
  Streams multi-camera frames and perception summaries to a TCP (or callback) sink.
  Designed for 20 Hz deterministic pacing aligned with openpilot modeld (DT_MDL = 50 ms).
  """

  def __init__(
    self,
    sources: Mapping[TeslaCameraId, CameraSource],
    target_host: str = "192.168.77.1",
    target_port: int = 5810,
    fps: float = 20.0,
    send_frames: bool = True,
    perception_fn: Callable[[dict[TeslaCameraId, CapturedFrame]], PerceptionPacket] | None = None,
    transport_sink: Callable[[bytes], None] | None = None,
  ) -> None:
    self.sources = sources
    self.target_host = target_host
    self.target_port = int(target_port)
    self.fps = float(fps)
    self.send_frames = bool(send_frames)
    self.perception_fn = perception_fn
    self._transport_sink = transport_sink
    self._sock: socket.socket | None = None
    self._seq_id = 0
    self._dropped: dict[TeslaCameraId, int] = {cid: 0 for cid in sources}

  def connect(self, timeout_s: float = 2.0) -> bool:
    if self._transport_sink is not None:
      return True
    self.close_socket()
    try:
      sock = socket.create_connection((self.target_host, self.target_port), timeout=timeout_s)
      sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
      self._sock = sock
      return True
    except OSError:
      self._sock = None
      return False

  def close_socket(self) -> None:
    if self._sock is not None:
      try:
        self._sock.close()
      except OSError:
        pass
      self._sock = None

  def _send_bytes(self, raw: bytes) -> bool:
    if self._transport_sink is not None:
      self._transport_sink(raw)
      return True
    if self._sock is None and not self.connect():
      return False
    assert self._sock is not None
    try:
      self._sock.sendall(raw)
      return True
    except OSError:
      self.close_socket()
      return False

  def step(self) -> int:
    """Capture one synchronized tick across all configured cameras and emit packets."""
    frames: dict[TeslaCameraId, CapturedFrame] = {}
    health: list[CameraHealthSummary] = []
    packets_sent = 0
    tick_start_ns = time.monotonic_ns()

    for cam_id, src in self.sources.items():
      frame = src.read_frame()
      if frame is None:
        self._dropped[cam_id] += 1
        health.append(CameraHealthSummary(
          cam_id=int(cam_id),
          fps=0.0,
          latency_ms=0.0,
          dropped_frames=self._dropped[cam_id],
          online=False,
        ))
        continue
      frames[cam_id] = frame
      send_ts_ns = time.monotonic_ns()
      cap_lat_ms = max(0.0, (send_ts_ns - frame.capture_ts_ns) / 1e6)
      health.append(CameraHealthSummary(
        cam_id=int(cam_id),
        fps=self.fps,
        latency_ms=cap_lat_ms,
        dropped_frames=self._dropped[cam_id],
        online=True,
      ))
      if self.send_frames:
        pkt = FramePacket(
          cam_id=frame.cam_id,
          pixel_format=frame.pixel_format,
          frame_id=frame.frame_id,
          capture_ts_ns=frame.capture_ts_ns,
          send_ts_ns=send_ts_ns,
          width=frame.width,
          height=frame.height,
          payload=frame.data,
        )
        if self._send_bytes(encode_frame_packet(pkt)):
          packets_sent += 1

    self._seq_id += 1
    if self.perception_fn is not None:
      perc = self.perception_fn(frames)
      if not perc.camera_health:
        perc = PerceptionPacket(
          seq_id=self._seq_id,
          capture_ts_ns=tick_start_ns,
          vehicles=perc.vehicles,
          lanes=perc.lanes,
          camera_health=tuple(health),
          tapbox_temp_c=perc.tapbox_temp_c,
          model_name=perc.model_name,
        )
    else:
      perc = PerceptionPacket(
        seq_id=self._seq_id,
        capture_ts_ns=tick_start_ns,
        vehicles=(),
        lanes=SideLaneObservation(),
        camera_health=tuple(health),
      )

    if self._send_bytes(encode_perception_packet(perc)):
      packets_sent += 1
    return packets_sent

  def run(self, max_ticks: int | None = None) -> None:
    period = 1.0 / max(1.0, self.fps)
    ticks = 0
    try:
      while max_ticks is None or ticks < max_ticks:
        t0 = time.monotonic()
        self.step()
        ticks += 1
        sleep_s = period - (time.monotonic() - t0)
        if sleep_s > 0.0:
          time.sleep(sleep_s)
    finally:
      self.close()

  def close(self) -> None:
    self.close_socket()
    for src in self.sources.values():
      src.close()


def build_sources(
  mode: str,
  cam_ids: Iterable[TeslaCameraId] = LIVE_DRIVING_PRIORITY_CAMERAS[:5],
  video_map: dict[TeslaCameraId, str] | None = None,
) -> dict[TeslaCameraId, CameraSource]:
  sources: dict[TeslaCameraId, CameraSource] = {}
  for cid in cam_ids:
    cfg = MODEL_Y_JUNIPER_HW4_CAMERAS[cid]
    if mode == "synthetic":
      sources[cid] = SyntheticPatternSource(cfg)
    elif mode == "v4l2":
      sources[cid] = V4L2Source(cfg)
    elif mode == "video":
      if not video_map or cid not in video_map:
        raise ValueError(f"Missing video path for camera {cfg.name}")
      sources[cid] = VideoFileSource(cfg, video_map[cid])
    else:
      raise ValueError(f"Unknown capture mode: {mode}")
  return sources


def main() -> int:
  parser = argparse.ArgumentParser(description="Heliora Jetson Tap-Box multi-camera streamer")
  parser.add_argument("--mode", choices=["synthetic", "v4l2", "video"], default="synthetic")
  parser.add_argument("--target-ip", default="192.168.77.1", help="comma four USB-C Ethernet IP")
  parser.add_argument("--port", type=int, default=5810)
  parser.add_argument("--fps", type=float, default=20.0)
  parser.add_argument("--ticks", type=int, default=None, help="Stop after N ticks (for testing)")
  parser.add_argument("--no-frames", action="store_true", help="Send only perception sidecar packets")
  parser.add_argument("--detect", action="store_true", help="Run YOLOX-Nano side/rear detector on captured frames")
  parser.add_argument("--onnx", default=None, help="Optional detector ONNX path")
  args = parser.parse_args()

  sources = build_sources(args.mode)
  perception_fn = None
  if args.detect:
    from openpilot.system.heliora_multicam.detector import YoloxNanoDetector
    from openpilot.system.heliora_multicam.runtime import SidePerceptionRuntime, frame_to_bgr
    runtime = SidePerceptionRuntime(YoloxNanoDetector(args.onnx) if args.onnx else YoloxNanoDetector())

    def perception_fn(frames):
      images = {}
      for cid, fr in frames.items():
        images[int(cid)] = frame_to_bgr(fr.data, fr.width, fr.height, int(fr.pixel_format))
      return runtime.process_images(images)

  svc = TapBoxService(
    sources=sources,
    target_host=args.target_ip,
    target_port=args.port,
    fps=args.fps,
    send_frames=not args.no_frames,
    perception_fn=perception_fn,
  )
  svc.run(max_ticks=args.ticks)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
