"""Align TeslaCam SEI telemetry with comma four route logs by cross-correlation.

Both recordings observe the same vehicle motion, so speed (and steering angle) traces
line up at one time offset. We resample both to a common grid, z-normalise, and take the
lag of maximum normalised cross-correlation, refined to sub-sample precision with a
parabolic fit. Speed is the primary signal; steering is used as a cross-check.

Comma inputs:
  * CSV with columns t (seconds) and v_ego / speed, optionally steering_angle / steeringAngleDeg
  * openpilot rlog / qlog (.zst, .bz2 or plain) if pycapnp + openpilot are importable
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Alignment:
  offset_s: float          # t_comma = t_tesla + offset_s
  correlation: float       # peak normalised correlation of the primary signal
  steer_offset_s: float | None
  steer_correlation: float | None
  overlap_s: float
  confident: bool


def _resample(t: np.ndarray, x: np.ndarray, grid: np.ndarray) -> np.ndarray:
  ok = np.isfinite(t) & np.isfinite(x)
  return np.interp(grid, t[ok], x[ok])


def _znorm(x: np.ndarray) -> np.ndarray:
  s = np.std(x)
  return (x - np.mean(x)) / s if s > 1e-9 else np.zeros_like(x)


def xcorr_offset(t_ref: np.ndarray, x_ref: np.ndarray, t_other: np.ndarray, x_other: np.ndarray,
                 max_lag_s: float | None = None, dt: float = 0.05, min_overlap_s: float = 10.0,
                 use_abs: bool = False) -> tuple[float, float, float]:
  """Return (offset, peak_corr, overlap_s) such that t_other ~= t_ref + offset.

  Both time bases may start at arbitrary origins (e.g. clip-relative vs boot time).
  """
  t_ref = np.asarray(t_ref, float)
  t_other = np.asarray(t_other, float)
  t_ref = t_ref - t_ref[0]
  t_other = t_other - t_other[0]
  g_ref = np.arange(0, t_ref[-1] + dt / 2, dt)
  g_oth = np.arange(0, t_other[-1] + dt / 2, dt)
  a = _znorm(_resample(t_ref, np.asarray(x_ref, float), g_ref))
  b = _znorm(_resample(t_other, np.asarray(x_other, float), g_oth))
  n, m = len(a), len(b)
  # lag k: compare a[i] with b[i + k]; offset = k*dt + (t_other0 - t_ref0) handled by caller origins
  lags = np.arange(-(n - 1), m)
  corr = np.full(len(lags), -np.inf)
  overlap = np.zeros(len(lags))
  min_n = int(min_overlap_s / dt)
  for idx, k in enumerate(lags):
    i0 = max(0, -k)
    i1 = min(n, m - k)
    if i1 - i0 < min_n:
      continue
    aa = a[i0:i1]
    bb = b[i0 + k:i1 + k]
    sa, sb = np.std(aa), np.std(bb)
    if sa < 1e-6 or sb < 1e-6:
      continue
    corr[idx] = np.mean((aa - aa.mean()) * (bb - bb.mean())) / (sa * sb)
    overlap[idx] = (i1 - i0) * dt
  if max_lag_s is not None:
    corr[np.abs(lags * dt) > max_lag_s] = -np.inf
  # use_abs: the two sources may use opposite sign conventions (e.g. steering angle)
  score = np.where(np.isfinite(corr), np.abs(corr), corr) if use_abs else corr
  best = int(np.argmax(score))
  if not np.isfinite(corr[best]):
    return float("nan"), float("nan"), 0.0
  frac = 0.0
  if 0 < best < len(corr) - 1 and np.isfinite(corr[best - 1]) and np.isfinite(corr[best + 1]):
    y0, y1, y2 = score[best - 1], score[best], score[best + 1]
    den = y0 - 2 * y1 + y2
    if abs(den) > 1e-12:
      frac = 0.5 * (y0 - y2) / den
  # a[i] ~ b[i+k]  => other time of same event = ref time + k*dt (both relative to their own start)
  # absolute: (t_other - t_other[0]) = (t_ref - t_ref[0]) + lag  => t_other = t_ref + lag + t_other[0] - t_ref[0]
  lag = (lags[best] + frac) * dt
  return float(lag), float(corr[best]), float(overlap[best])


def align_teslacam_to_comma(tesla: pd.DataFrame, comma: pd.DataFrame, dt: float = 0.05,
                            max_lag_s: float | None = None) -> Alignment:
  """Align Tesla telemetry (t_session, speed_signed_mps, steering_wheel_angle) to comma data.

  comma columns: t, and one of v_ego/speed/speed_mps; optional steering_angle/steeringAngleDeg.
  Returns offset so that t_comma = t_tesla + offset (times as given in the inputs).
  """
  tcol_v = next(c for c in ("v_ego", "speed", "speed_mps", "speed_signed_mps") if c in comma.columns)
  tt = tesla["t_session"].to_numpy(float) if "t_session" in tesla.columns else tesla["t"].to_numpy(float)
  tv = tesla["speed_signed_mps"].to_numpy(float) if "speed_signed_mps" in tesla.columns else tesla["vehicle_speed_mps"].to_numpy(float)
  ct = comma["t"].to_numpy(float)
  cv = comma[tcol_v].to_numpy(float)
  lag, corr, ov = xcorr_offset(tt - tt[0], tv, ct - ct[0], cv, max_lag_s=max_lag_s, dt=dt)
  offset = lag + ct[0] - tt[0]

  s_off = s_corr = None
  scol = next((c for c in ("steering_angle", "steeringAngleDeg", "steering_angle_deg") if c in comma.columns), None)
  if scol and "steering_wheel_angle" in tesla.columns:
    slag, sc, _ = xcorr_offset(tt - tt[0], tesla["steering_wheel_angle"].to_numpy(float), ct - ct[0],
                               comma[scol].to_numpy(float), max_lag_s=max_lag_s, dt=dt, use_abs=True)
    # steering sign may be inverted between sources; correlation sign tells us, magnitude matters
    s_off = slag + ct[0] - tt[0]
    s_corr = sc
  confident = bool(np.isfinite(corr) and corr > 0.8 and ov >= 10.0)
  if s_off is not None and np.isfinite(s_corr) and abs(s_corr) > 0.6 and abs(s_off - offset) > 0.5:
    confident = False
  return Alignment(float(offset), float(corr), None if s_off is None else float(s_off),
                   None if s_corr is None else float(s_corr), float(ov), confident)


def load_comma_csv(path: str | Path) -> pd.DataFrame:
  return pd.read_csv(path)


def load_comma_rlog(path: str | Path) -> pd.DataFrame:
  """Extract carState speed/steer from an openpilot rlog/qlog (needs openpilot + pycapnp)."""
  from openpilot.tools.lib.logreader import LogReader  # noqa: PLC0415
  rows = []
  for msg in LogReader(str(path)):
    if msg.which() == "carState":
      cs = msg.carState
      rows.append((msg.logMonoTime / 1e9, cs.vEgo, cs.steeringAngleDeg))
  df = pd.DataFrame(rows, columns=["t", "v_ego", "steeringAngleDeg"])
  return df
