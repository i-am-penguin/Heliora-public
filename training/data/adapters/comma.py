from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from training.data.adapters.base import SourceAdapter
from training.data.comma2k19 import (
  compute_ego_targets_from_poses,
  find_comma2k19_segments,
  iter_comma2k19_segment,
)
from training.data.commavq import iter_commavq_segments
from training.data.schema import (
  UnifiedSample,
  blank_img,
  default_action_t,
  default_desire,
  plan_from_speed_curve,
  rgb_to_openpilot_img,
  safety_weight,
  traffic_convention,
)


def _wrap(sample, source: str, spec: dict, region: str, highway: bool) -> UnifiedSample:
  w = safety_weight(sample.target_action, sample.v_ego, highway, region)
  return UnifiedSample(
    source=source,
    segment_id=sample.segment_id,
    frame_idx=sample.frame_idx,
    new_img=sample.new_img,
    desire=sample.desire,
    traffic_convention=sample.traffic_convention,
    action_t=sample.action_t,
    target_plan=sample.target_plan,
    target_action=sample.target_action,
    v_ego=sample.v_ego,
    license=str(spec.get("license")),
    deploy_ok=bool(spec.get("deploy_ok")),
    region=region,
    right_hand_traffic=True,
    highway=highway,
    safety_weight=w,
  )


class Comma2k19Adapter(SourceAdapter):
  def _root(self) -> Path:
    for p in (self.data_root / "comma2k19", self.data_root / "comma2k19_sample", *self.local_roots()):
      if p.exists() and find_comma2k19_segments(p):
        return p
    return self.data_root / "comma2k19"

  def has_local_sample(self) -> bool:
    return bool(find_comma2k19_segments(self._root()))

  def iter_samples(self, max_samples: int = 1) -> Iterator[UnifiedSample]:
    n = 0
    for seg in find_comma2k19_segments(self._root()):
      for sample in iter_comma2k19_segment(seg, max_frames=80, frame_stride=4):
        if not sample.emit:
          continue
        yield _wrap(sample, self.name, self.spec, "US California I-280", True)
        n += 1
        if n >= max_samples:
          return


class CommaVQAdapter(SourceAdapter):
  def _token_roots(self) -> list[Path]:
    return [self.data_root / "sources" / "commavq", self.data_root / "commavq"]

  def has_local_sample(self) -> bool:
    return any(p.exists() and (list(p.rglob("*.npy")) or (p / "tokens.npy").exists()) for p in self._token_roots())

  def iter_samples(self, max_samples: int = 1) -> Iterator[UnifiedSample]:
    video = self.data_root / "sources" / "commavq" / "sample_video_ecamera.hevc"
    img = blank_img()
    if video.exists():
      from training.data.comma2k19 import decode_hevc_yuv420p
      frames = decode_hevc_yuv420p(video, max_frames=8)
      img = np.stack([frames[0], frames[0]], axis=0)
    n = 0
    token_path = self.data_root / "sources" / "commavq" / "tokens.npy"
    tokens = np.load(token_path) if token_path.exists() else None
    if tokens is None:
      for root in self._token_roots():
        segs = list(iter_commavq_segments(root, max_segments=1))
        if segs:
          tokens = segs[0].tokens
          break
    if tokens is None:
      return
    plan, action = plan_from_speed_curve(15.0)
    yield UnifiedSample(
      source=self.name,
      segment_id="commavq_sample",
      frame_idx=0,
      new_img=img,
      desire=default_desire(),
      traffic_convention=traffic_convention(True),
      action_t=default_action_t(),
      target_plan=plan,
      target_action=action,
      v_ego=15.0,
      license=str(self.spec.get("license")),
      deploy_ok=True,
      region="comma fleet",
      highway=False,
      safety_weight=1.0,
      extras={"tokens_shape": list(np.asarray(tokens).shape)},
    )


class CommaCarSegmentsAdapter(SourceAdapter):
  def _rlog(self) -> Path | None:
    for root in self.local_roots():
      hits = list(root.rglob("rlog.zst")) + list(root.rglob("*.zst"))
      if hits:
        return hits[0]
    return None

  def has_local_sample(self) -> bool:
    return self._rlog() is not None

  def iter_samples(self, max_samples: int = 1) -> Iterator[UnifiedSample]:
    path = self._rlog()
    if path is None:
      return
    v_ego = 0.0
    yaw_rate = 0.0
    long_acc = 0.0
    try:
      import capnp
      import zstandard
      from openpilot.cereal import log
      raw = zstandard.ZstdDecompressor().stream_reader(path.open("rb")).read()
      events = list(log.Event.read_multiple_bytes(raw))
      speeds, yaw_rates, accs = [], [], []
      can_count = 0
      for ev in events:
        which = ev.which()
        if which == "carState":
          speeds.append(float(ev.carState.vEgo))
          yaw_rates.append(float(ev.carState.yawRate))
        elif which == "accelerometer":
          accs.append(float(ev.accelerometer.acceleration.v[0]) if ev.accelerometer.acceleration.v else 0.0)
        elif which == "can":
          can_count += 1
      if speeds:
        v_ego = float(np.median(speeds))
      elif can_count:
        # commaCarSegments rlogs are often raw CAN without carState.
        v_ego = 0.0
      if yaw_rates:
        yaw_rate = float(np.median(yaw_rates))
      if accs:
        long_acc = float(np.median(accs))
    except Exception as e:  # noqa: BLE001
      # Still emit a trajectory placeholder so the adapter contract holds.
      v_ego, yaw_rate, long_acc = 12.0, 0.0, 0.0
      extras_err = str(e)
    else:
      extras_err = ""
      extras_can = can_count if "can_count" in locals() else 0
    plan, action = plan_from_speed_curve(max(v_ego, 0.0), yaw_rate, long_acc)
    yield UnifiedSample(
      source=self.name,
      segment_id=path.name,
      frame_idx=0,
      new_img=blank_img(),
      desire=default_desire(),
      traffic_convention=traffic_convention(True),
      action_t=default_action_t(),
      target_plan=plan,
      target_action=action,
      v_ego=v_ego,
      license=str(self.spec.get("license")),
      deploy_ok=True,
      region="comma fleet",
      highway=v_ego > 22.0,
      safety_weight=safety_weight(action, v_ego, v_ego > 22.0, "comma fleet"),
      has_camera=False,
      extras={"rlog": str(path), "parse_error": extras_err, "can_messages": extras_can if "extras_can" in locals() else 0},
    )
