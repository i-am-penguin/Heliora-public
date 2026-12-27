from __future__ import annotations

from typing import Iterator

from training.data.adapters.base import SourceAdapter
from training.data.comma2k19 import iter_synthetic_samples
from training.data.schema import UnifiedSample, safety_weight


class _SyntheticAdapter(SourceAdapter):
  def has_local_sample(self) -> bool:
    return True

  def available_without_login(self) -> bool:
    return True

  def iter_samples(self, max_samples: int = 1) -> Iterator[UnifiedSample]:
    n = 0
    for sample in iter_synthetic_samples(num_frames=max(8, max_samples), seed=7):
      w = safety_weight(sample.target_action, sample.v_ego, True, "synthetic RHT highway")
      yield UnifiedSample(
        source=self.name,
        segment_id=sample.segment_id,
        frame_idx=sample.frame_idx,
        new_img=sample.new_img,
        desire=sample.desire,
        traffic_convention=sample.traffic_convention,
        action_t=sample.action_t,
        target_plan=sample.target_plan,
        target_action=sample.target_action,
        v_ego=sample.v_ego,
        license=str(self.spec.get("license")),
        deploy_ok=True,
        region="synthetic RHT highway",
        right_hand_traffic=True,
        highway=True,
        safety_weight=w,
      )
      n += 1
      if n >= max_samples:
        return


class CarlaAdapter(_SyntheticAdapter):
  pass


class MetaDriveAdapter(_SyntheticAdapter):
  pass
