"""
Planning consumers of Tesla side/rear tracks.

All helpers are conservative: they may add caution (block a lane change, inject a
closer lead, raise occupancy) and never relax stock panda / CAN BSM limits.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace

from tools.heliora_tapbox.protocol import SideVehicleTrack

MIN_CONF = 0.45
OCC_X_MIN_M = -12.0
OCC_X_MAX_M = 8.0
OCC_MAX_GAP_M = 2.6

CUTIN_X_MIN_M = 2.0
CUTIN_X_MAX_M = 38.0
CUTIN_MAX_GAP_M = 3.4
CUTIN_MIN_LAT_CLOSE_MPS = 0.18
CUTIN_MIN_CONF = 0.50

REAR_CROSS_X_MIN_M = -8.0
REAR_CROSS_X_MAX_M = -0.4
REAR_CROSS_MAX_ABS_Y_M = 6.0
REAR_CROSS_MIN_VY_MPS = 0.45


@dataclass(frozen=True)
class CutInLead:
  present: bool = False
  d_rel_m: float = 200.0
  y_rel_m: float = 0.0
  v_lead_mps: float = 0.0
  v_rel_mps: float = 0.0
  confidence: float = 0.0
  track_id: int = -1
  cls_name: str = "vehicle"

  def as_radar_lead(self) -> SimpleNamespace:
    return SimpleNamespace(
      present=bool(self.present),
      dRel=float(self.d_rel_m),
      yRel=float(self.y_rel_m),
      vLead=float(self.v_lead_mps),
      vRel=float(self.v_rel_mps),
      vLeadK=float(self.v_lead_mps),
      aLeadK=0.0,
      aLeadTau=1.5,
      modelProb=float(self.confidence),
      radar=False,
      radarTrackId=int(self.track_id),
    )


@dataclass(frozen=True)
class SidePlanningCues:
  left_occupied: bool
  right_occupied: bool
  left_gap_m: float | None
  right_gap_m: float | None
  cut_in: CutInLead
  rear_cross_active: bool
  rear_cross_closing_mps: float
  rear_cross_side: str


def _ok(tr: SideVehicleTrack) -> bool:
  return (
    tr.confidence >= MIN_CONF
    and math.isfinite(tr.longitudinal_m)
    and math.isfinite(tr.lateral_gap_m)
  )


def adjacent_occupancy(tracks: tuple[SideVehicleTrack, ...], side: str) -> tuple[bool, float | None]:
  occupied = False
  min_gap: float | None = None
  rear = f"rear_{side}"
  for tr in tracks:
    if not _ok(tr) or tr.side not in (side, rear):
      continue
    if not (OCC_X_MIN_M <= tr.longitudinal_m <= OCC_X_MAX_M):
      continue
    if tr.lateral_gap_m > OCC_MAX_GAP_M:
      continue
    occupied = True
    if min_gap is None or tr.lateral_gap_m < min_gap:
      min_gap = float(tr.lateral_gap_m)
  return occupied, min_gap


def detect_cut_in(tracks: tuple[SideVehicleTrack, ...], v_ego_mps: float) -> CutInLead:
  best: CutInLead = CutInLead()
  best_score = -1.0
  for tr in tracks:
    if tr.confidence < CUTIN_MIN_CONF or not _ok(tr):
      continue
    if tr.cls_name == "pedestrian":
      continue
    if not (CUTIN_X_MIN_M <= tr.longitudinal_m <= CUTIN_X_MAX_M):
      continue
    if tr.side not in ("left", "right"):
      continue
    if tr.lateral_gap_m > CUTIN_MAX_GAP_M:
      continue
    closing_lat = tr.lateral_closing_mps if math.isfinite(tr.lateral_closing_mps) else 0.0
    # Also treat a shrinking ISO |y| toward the ego lane as a cut-in cue
    y = tr.y_m if math.isfinite(tr.y_m) and tr.y_m != 0.0 else (
      (tr.lateral_gap_m + 1.91) if tr.side == "left" else -(tr.lateral_gap_m + 1.91)
    )
    toward_ego = (tr.side == "left" and tr.vy_mps < -CUTIN_MIN_LAT_CLOSE_MPS) or (
      tr.side == "right" and tr.vy_mps > CUTIN_MIN_LAT_CLOSE_MPS
    )
    if closing_lat < CUTIN_MIN_LAT_CLOSE_MPS and not toward_ego:
      continue
    # Extra lead candidate: bumper-to-bumper-ish range along ego x
    d_rel = max(1.5, float(tr.longitudinal_m) - 2.4)
    v_lead = max(0.0, float(v_ego_mps) + float(tr.vx_mps))
    score = tr.confidence * (1.0 + max(closing_lat, abs(tr.vy_mps))) / max(d_rel, 1.0)
    if score > best_score:
      best_score = score
      best = CutInLead(
        present=True,
        d_rel_m=d_rel,
        y_rel_m=float(-y),  # openpilot yRel is +right / -left relative; radar uses -lead.y
        v_lead_mps=v_lead,
        v_rel_mps=v_lead - float(v_ego_mps),
        confidence=float(tr.confidence),
        track_id=int(tr.track_id),
        cls_name=tr.cls_name,
      )
  return best


def detect_rear_cross(tracks: tuple[SideVehicleTrack, ...]) -> tuple[bool, float, str]:
  active = False
  closing = 0.0
  side = ""
  for tr in tracks:
    if not _ok(tr):
      continue
    y = tr.y_m if math.isfinite(tr.y_m) else 0.0
    if not (REAR_CROSS_X_MIN_M <= tr.longitudinal_m <= REAR_CROSS_X_MAX_M):
      continue
    if abs(y) > REAR_CROSS_MAX_ABS_Y_M and tr.lateral_gap_m > 4.0:
      continue
    vy = tr.vy_mps if math.isfinite(tr.vy_mps) else 0.0
    crossing = abs(vy) >= REAR_CROSS_MIN_VY_MPS or (
      tr.cls_name == "pedestrian" and abs(vy) >= 0.25
    )
    if not crossing:
      continue
    active = True
    closing = max(closing, abs(vy), max(0.0, tr.closing_speed_mps))
    side = "left" if y >= 0.0 else "right"
  return active, float(closing), side


def compute_planning_cues(tracks: tuple[SideVehicleTrack, ...], v_ego_mps: float) -> SidePlanningCues:
  left_occ, left_gap = adjacent_occupancy(tracks, "left")
  right_occ, right_gap = adjacent_occupancy(tracks, "right")
  rear_active, rear_close, rear_side = detect_rear_cross(tracks)
  return SidePlanningCues(
    left_occupied=left_occ,
    right_occupied=right_occ,
    left_gap_m=left_gap,
    right_gap_m=right_gap,
    cut_in=detect_cut_in(tracks, v_ego_mps),
    rear_cross_active=rear_active,
    rear_cross_closing_mps=rear_close,
    rear_cross_side=rear_side,
  )


def merge_cutin_lead(radar_lead_one, radar_lead_two, cut_in: CutInLead):
  """
  Return an extra lead only when it is more conservative than stock leads.
  Never replaces a closer stock lead with a farther side-camera estimate.
  """
  if not cut_in.present:
    return None
  stock_d = 1e9
  for ld in (radar_lead_one, radar_lead_two):
    if ld is not None and getattr(ld, "present", False):
      stock_d = min(stock_d, float(ld.dRel))
  if cut_in.d_rel_m >= stock_d - 0.5:
    return None
  return cut_in.as_radar_lead()
