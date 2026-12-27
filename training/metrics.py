"""Shared trajectory metrics for Heliora training and held-out evaluation."""
from __future__ import annotations

import numpy as np

from training.data.comma2k19 import IDX_N, PLAN_WIDTH, T_IDXS


def plan_mu_from_raw(plan_raw: np.ndarray) -> np.ndarray:
  n_vals = IDX_N * PLAN_WIDTH
  return np.asarray(plan_raw)[..., :n_vals].reshape(-1, IDX_N, PLAN_WIDTH)


def trajectory_metrics(pred_plan_raw: np.ndarray, target_plan: np.ndarray) -> dict[str, float]:
  """ADE / FDE / lateral MAE / near-term p99 lateral error for a batch of plans."""
  pred_mu = plan_mu_from_raw(pred_plan_raw)
  target = np.asarray(target_plan).reshape(-1, IDX_N, PLAN_WIDTH)
  pos_diff = pred_mu[:, :, 0:3] - target[:, :, 0:3]
  ade = np.mean(np.linalg.norm(pos_diff[:, :, 0:2], axis=-1), axis=-1)
  fde = np.linalg.norm(pos_diff[:, -1, 0:2], axis=-1)
  lat_abs = np.abs(pos_diff[:, :, 1])
  near_mask = T_IDXS <= 3.0
  lat_near = np.mean(lat_abs[:, near_mask], axis=-1)
  lat_max_near = np.max(lat_abs[:, near_mask], axis=-1)
  return {
    "plan_ade_m": float(np.mean(ade)),
    "plan_fde_m": float(np.mean(fde)),
    "plan_lat_mae_m": float(np.mean(lat_abs)),
    "plan_lat_near_mae_m": float(np.mean(lat_near)),
    "plan_long_mae_m": float(np.mean(np.abs(pos_diff[:, :, 0]))),
    "max_lat_err_p99_m": float(np.percentile(lat_max_near, 99)),
  }
