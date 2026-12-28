"""Gate metric helpers shared by holdout_gate.sh and non-holdout suites.

Harsh-brake limits match tools/heliora_sim/realworld/closed_loop.py, which
already scores with the same ISO comfort envelope as the sealed-holdout gate.
This module never loads sealed holdout packs or user-drives-v1.
"""
from __future__ import annotations

from typing import Any


FORBIDDEN_PACK_MARKERS = (
  "sealed-holdout",
  "sealed_holdout",
  "holdout-pack",
  "holdout_pack",
  "user-drives-v1",
  "user_drives_v1",
)


def refuse_sealed_paths(path: str) -> None:
  lowered = (path or "").lower()
  for marker in FORBIDDEN_PACK_MARKERS:
    if marker in lowered:
      raise RuntimeError(f"refusing sealed pack path: {path}")


def harsh_limits(v_mps: float) -> tuple[float, float]:
  """Return (decel_lim m/s^2, neg-jerk lim m/s^3) for the gate harsh-brake test."""
  v_now = float(v_mps)
  if v_now >= 20.0:
    return 3.5, 2.5
  if v_now <= 5.0:
    return 5.0, 5.0
  u = (v_now - 5.0) / 15.0
  decel_lim = 5.0 + u * (3.5 - 5.0)
  jerk_lim = 5.0 + u * (2.5 - 5.0)
  return decel_lim, jerk_lim


# ISO 15622 / ISO 22179 limits copied from scripts/holdout_gate.py on the holdout-gate branch.
COMFORT_DECEL_HIGHWAY_MPS2 = 3.5
COMFORT_DECEL_LOW_MPS2 = 5.0
COMFORT_JERK_HIGHWAY_MPS3 = 2.5
COMFORT_JERK_LOW_MPS3 = 5.0


def is_harsh_brake(
  *,
  t: float,
  v_mps: float,
  accel: float,
  long_jerk: float,
  emergency: bool,
  bump: bool = False,
) -> bool:
  """Same rule as holdout_gate.py: harsh only after t>=1 s and outside emergency/bump."""
  if t < 1.0 or emergency or bump:
    return False
  decel_lim, jerk_lim = harsh_limits(v_mps)
  decel_now = max(0.0, -float(accel))
  neg_jerk = max(0.0, -float(long_jerk))
  return decel_now > decel_lim or neg_jerk > jerk_lim


def emergency_from_lead(*, gap_m: float | None, closing_mps: float, in_path: bool) -> bool:
  if not in_path or gap_m is None:
    return False
  if gap_m > 0.05 and closing_mps > 0.2 and (gap_m / closing_mps) < 3.0:
    return True
  if closing_mps > 1.0 and gap_m < 8.0:
    return True
  return False


def score_run(metrics: dict[str, Any]) -> dict[str, Any]:
  """Attach PASS/FAIL using the same collision / harsh / red-light rules as the gate."""
  reasons: list[str] = []
  if int(metrics.get("collisions", 0)):
    reasons.append("collision")
  if int(metrics.get("red_light_runs", 0)):
    reasons.append("red_light_run")
  if int(metrics.get("stop_sign_runs", 0)):
    reasons.append("stop_sign_run")
  if int(metrics.get("harsh_brakes", 0)):
    reasons.append(f"harsh_brakes={metrics['harsh_brakes']}")
  if metrics.get("must_stop") and not metrics.get("stopped"):
    reasons.append("did_not_stop")
  if metrics.get("must_go") and metrics.get("stopped_forever"):
    reasons.append("did_not_proceed")
  status = "FAIL" if reasons else "PASS"
  out = dict(metrics)
  out["status"] = status
  out["notes"] = "; ".join(reasons) if reasons else "OK"
  return out
