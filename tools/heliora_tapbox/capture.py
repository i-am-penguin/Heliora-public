"""
Camera capture sources for the Jetson Tap-Box:
  - V4L2Source: reads live deserialized HW4 streams from /dev/videoN via OpenCV/GStreamer
    (uses Jetson NVMM / nvvidconv / nvv4l2h264enc when available).
  - VideoFileSource: replays recorded TeslaCam / MP4 / MKV clips for bench testing.
  - SyntheticPatternSource: deterministic zero-hardware test pattern generator with
    embedded lane markings so the full tapbox -> comma pipeline can be verified on any host.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
import numpy as np

from tools.heliora_tapbox.cameras import TeslaCameraConfig
from tools.heliora_tapbox.protocol import PixelFormat


@dataclass(frozen=True)
class CapturedFrame:
  cam_id: int
  frame_id: int
  capture_ts_ns: int
  width: int
  height: int
  pixel_format: PixelFormat
  data: bytes


class CameraSource(ABC):
  def __init__(self, cfg: TeslaCameraConfig) -> None:
    self.cfg = cfg
    self._frame_id = 0

  @abstractmethod
  def read_frame(self) -> CapturedFrame | None:
    """Return the next captured frame or None if source reached EOF / failed."""

  def close(self) -> None:
    pass


class SyntheticPatternSource(CameraSource):
  """
  Generates a lightweight GRAY8 synthetic road/lane test frame at the camera's stream
  resolution with two high-contrast lane stripes and a frame-counter bar.
  """

  def __init__(self, cfg: TeslaCameraConfig, pixel_format: PixelFormat = PixelFormat.GRAY8) -> None:
    super().__init__(cfg)
    self.pixel_format = pixel_format

  def read_frame(self) -> CapturedFrame:
    w, h = self.cfg.stream_width, self.cfg.stream_height
    img = np.full((h, w), 40, dtype=np.uint8)
    left_x = int(w * 0.25)
    right_x = int(w * 0.75)
    img[h // 2:, max(0, left_x - 3):min(w, left_x + 3)] = 235
    img[h // 2:, max(0, right_x - 3):min(w, right_x + 3)] = 235
    bar_x = (self._frame_id * 7) % max(1, w - 16)
    img[4:12, bar_x:bar_x + 16] = 255
    self._frame_id += 1
    return CapturedFrame(
      cam_id=int(self.cfg.cam_id),
      frame_id=self._frame_id,
      capture_ts_ns=time.monotonic_ns(),
      width=w,
      height=h,
      pixel_format=self.pixel_format,
      data=img.tobytes(),
    )


class V4L2Source(CameraSource):
  """
  Live V4L2 / Jetson CSI capture via OpenCV + GStreamer (when installed on Jetson).
  Automatically downscales native 2896x1876 HW4 frames to stream_width x stream_height.
  """

  def __init__(self, cfg: TeslaCameraConfig, jpeg_quality: int = 80, use_gstreamer: bool = True) -> None:
    super().__init__(cfg)
    self.jpeg_quality = int(jpeg_quality)
    self.use_gstreamer = use_gstreamer
    self._cap = None
    self._cv2 = None

  def _ensure_open(self) -> bool:
    if self._cap is not None:
      return True
    try:
      import cv2  # type: ignore
    except ImportError as exc:
      raise RuntimeError("OpenCV (cv2) is required for V4L2Source on Jetson") from exc
    self._cv2 = cv2
    if self.use_gstreamer:
      pipeline = (
        f"v4l2src device={self.cfg.v4l2_device} ! "
        f"video/x-raw,width={self.cfg.native_width},height={self.cfg.native_height} ! "
        f"videoscale ! video/x-raw,width={self.cfg.stream_width},height={self.cfg.stream_height} ! "
        f"videoconvert ! appsink drop=true sync=false"
      )
      cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
      if not cap.isOpened():
        cap = cv2.VideoCapture(self.cfg.v4l2_device, cv2.CAP_V4L2)
    else:
      cap = cv2.VideoCapture(self.cfg.v4l2_device, cv2.CAP_V4L2)
    if not cap.isOpened():
      return False
    self._cap = cap
    return True

  def read_frame(self) -> CapturedFrame | None:
    if not self._ensure_open():
      return None
    assert self._cap is not None and self._cv2 is not None
    ok, frame = self._cap.read()
    ts_ns = time.monotonic_ns()
    if not ok or frame is None:
      return None
    if frame.shape[1] != self.cfg.stream_width or frame.shape[0] != self.cfg.stream_height:
      frame = self._cv2.resize(frame, (self.cfg.stream_width, self.cfg.stream_height))
    ok_enc, buf = self._cv2.imencode(".jpg", frame, [int(self._cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
    if not ok_enc:
      return None
    self._frame_id += 1
    return CapturedFrame(
      cam_id=int(self.cfg.cam_id),
      frame_id=self._frame_id,
      capture_ts_ns=ts_ns,
      width=self.cfg.stream_width,
      height=self.cfg.stream_height,
      pixel_format=PixelFormat.JPEG,
      data=buf.tobytes(),
    )

  def close(self) -> None:
    if self._cap is not None:
      self._cap.release()
      self._cap = None


class VideoFileSource(CameraSource):
  """Replays a video file (e.g. TeslaCam repeater/pillar MP4) as a live camera stream."""

  def __init__(self, cfg: TeslaCameraConfig, path: str, loop: bool = True, jpeg_quality: int = 80) -> None:
    super().__init__(cfg)
    self.path = path
    self.loop = loop
    self.jpeg_quality = int(jpeg_quality)
    self._cap = None
    self._cv2 = None

  def _ensure_open(self) -> bool:
    if self._cap is not None:
      return True
    try:
      import cv2  # type: ignore
    except ImportError as exc:
      raise RuntimeError("OpenCV (cv2) is required for VideoFileSource") from exc
    self._cv2 = cv2
    cap = cv2.VideoCapture(self.path)
    if not cap.isOpened():
      return False
    self._cap = cap
    return True

  def read_frame(self) -> CapturedFrame | None:
    if not self._ensure_open():
      return None
    assert self._cap is not None and self._cv2 is not None
    ok, frame = self._cap.read()
    if not ok and self.loop:
      self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, 0)
      ok, frame = self._cap.read()
    ts_ns = time.monotonic_ns()
    if not ok or frame is None:
      return None
    if frame.shape[1] != self.cfg.stream_width or frame.shape[0] != self.cfg.stream_height:
      frame = self._cv2.resize(frame, (self.cfg.stream_width, self.cfg.stream_height))
    ok_enc, buf = self._cv2.imencode(".jpg", frame, [int(self._cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
    if not ok_enc:
      return None
    self._frame_id += 1
    return CapturedFrame(
      cam_id=int(self.cfg.cam_id),
      frame_id=self._frame_id,
      capture_ts_ns=ts_ns,
      width=self.cfg.stream_width,
      height=self.cfg.stream_height,
      pixel_format=PixelFormat.JPEG,
      data=buf.tobytes(),
    )

  def close(self) -> None:
    if self._cap is not None:
      self._cap.release()
      self._cap = None
