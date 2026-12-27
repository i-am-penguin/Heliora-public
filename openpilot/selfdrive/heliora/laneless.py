"""Confidence-weighted laneless corridor fusion for Heliora.

Stock openpilot already steers from the driving model's predicted path
(`modelV2.action.desiredCurvature`), not from painted lane lines. Heliora
features that *did* read `laneLines` / `laneLineProbs` / road edges must keep
working when markings are missing, faded, sand-covered, or conflicting.

This module never disables lateral control. When painted lines are weak it
blends, by confidence:
  * the model path (always available)
  * road edges
  * Tesla DAS CAN cues (LDW, BSM, side-collision, DAS_road 0x25D, pp offset)
  * lead / adjacent vehicle trajectories
"""
from __future__ import annotations

from dataclasses import dataclass
import math

# Typical UAE / Model Y lane half-width used when paint is gone.
DEFAULT_LANE_HALF_WIDTH_M = 1.825
DEFAULT_ROAD_HALF_WIDTH_M = 3.60
MIN_LINE_PROB = 0.50
WEAK_LINE_PROB = 0.25
MAX_ROAD_EDGE_STD = 1.0
PATH_CONFIDENCE = 0.80
EDGE_INSET_M = 0.30  # keep a small margin inside a detected road edge
ADJACENT_LANE_MIN_WIDTH_M = 2.4

# Tesla DAS_road (0x25D / 605) on tesla_model3_party.dbc — stop line + lights only.
DAS_ROAD_ADDR = 605
# Older Model S/X DAS_lanes (0x239 / 569) is not on the Model 3/Y party DBC.
DAS_LANES_ADDR_LEGACY = 569

# DAS_status.DAS_laneDepartureWarning
LDW_NONE = 0
LDW_LEFT = 1
LDW_RIGHT = 2
LDW_LEFT_SEVERE = 3
LDW_RIGHT_SEVERE = 4
LDW_SNA = 5


def _finite(x) -> bool:
  try:
    return math.isfinite(float(x))
  except (TypeError, ValueError):
    return False


def _clip01(x: float) -> float:
  if not _finite(x):
    return 0.0
  return float(min(1.0, max(0.0, float(x))))


@dataclass(frozen=True)
class CanLanelessCues:
  """Tesla DAS cues that remain useful when painted lines disappear."""
  lane_departure_warning: int = 0
  left_blindspot: bool = False
  right_blindspot: bool = False
  left_side_collision: bool = False
  right_side_collision: bool = False
  pp_offset_m: float | None = None  # DAS_status2.DAS_ppOffsetDesiredRamp
  stop_line_dist_m: float | None = None  # DAS_road.DAS_stopLineDist
  traffic_light_color: int = 0
  valid: bool = False


@dataclass(frozen=True)
class AdjacentVehicle:
  """Lead or adjacent vehicle in the openpilot frame (y < 0 left, y > 0 right)."""
  y_m: float
  x_m: float = 0.0
  confidence: float = 1.0


@dataclass(frozen=True)
class CorridorEstimate:
  """Fused near-field corridor around the ego vehicle / model path."""
  left_y: float
  right_y: float
  left_conf: float
  right_conf: float
  left_source: str
  right_source: str
  path_y: float
  line_confidence: float
  laneless: bool
  lane_to_left: bool
  lane_to_right: bool
  lateral_control_ok: bool = True  # never gated on painted lines


def line_confidence(left_prob: float, right_prob: float) -> float:
  return 0.5 * (_clip01(left_prob) + _clip01(right_prob))


def _edge_confident(edge_y: float | None, edge_std: float) -> bool:
  return edge_y is not None and _finite(edge_y) and _finite(edge_std) and float(edge_std) < MAX_ROAD_EDGE_STD


def _pick_side(
  *,
  painted_y: float | None,
  painted_prob: float,
  edge_y: float | None,
  edge_std: float,
  path_y: float,
  default_half: float,
  sign: float,
  adjacent: AdjacentVehicle | None,
) -> tuple[float, float, str]:
  """Return (bound_y, confidence, source) for one side. sign=-1 left, +1 right."""
  candidates: list[tuple[float, float, str]] = []

  if painted_y is not None and _finite(painted_y) and painted_prob >= WEAK_LINE_PROB:
    # Weight painted lines by probability; still usable when faded.
    candidates.append((float(painted_y), _clip01(painted_prob), "lane_line"))

  if _edge_confident(edge_y, edge_std):
    # Road edge is a hard outer bound; inset so the buffer stays on the pavement.
    inset = float(edge_y or 0.0) - sign * EDGE_INSET_M
    edge_conf = _clip01(1.0 - float(edge_std) / MAX_ROAD_EDGE_STD)
    candidates.append((inset, max(0.35, edge_conf), "road_edge"))

  if adjacent is not None and _finite(adjacent.y_m) and adjacent.confidence >= 0.4:
    # Adjacent vehicle trajectory implies a neighboring lane; bound is midway.
    mid = 0.5 * (float(path_y) + float(adjacent.y_m))
    candidates.append((mid, _clip01(adjacent.confidence) * 0.70, "adjacent_vehicle"))

  # Model path fallback: default half-width around the predicted path.
  path_bound = float(path_y) + sign * default_half
  candidates.append((path_bound, PATH_CONFIDENCE * 0.55, "model_path"))

  # Inverse-variance-style blend weighted by confidence.
  w_sum = 0.0
  y_sum = 0.0
  best_src = "model_path"
  best_w = -1.0
  for y, w, src in candidates:
    if w <= 0.0 or not _finite(y):
      continue
    w_sum += w
    y_sum += w * y
    if w > best_w:
      best_w = w
      best_src = src
  if w_sum <= 0.0:
    return path_bound, PATH_CONFIDENCE * 0.55, "model_path"
  return y_sum / w_sum, _clip01(best_w), best_src


def fuse_corridor(
  *,
  left_lane_y: float | None = None,
  left_lane_prob: float = 0.0,
  right_lane_y: float | None = None,
  right_lane_prob: float = 0.0,
  left_road_edge_y: float | None = None,
  left_road_edge_std: float = 1e6,
  right_road_edge_y: float | None = None,
  right_road_edge_std: float = 1e6,
  path_y: float = 0.0,
  outer_left_y: float | None = None,
  outer_left_prob: float = 0.0,
  outer_right_y: float | None = None,
  outer_right_prob: float = 0.0,
  adjacent_left: AdjacentVehicle | None = None,
  adjacent_right: AdjacentVehicle | None = None,
  can: CanLanelessCues | None = None,
  lane_half_width_m: float = DEFAULT_LANE_HALF_WIDTH_M,
) -> CorridorEstimate:
  """Blend lane lines, road edges, vehicles, CAN and the model path."""
  path = float(path_y) if _finite(path_y) else 0.0
  left_y, left_conf, left_src = _pick_side(
    painted_y=left_lane_y, painted_prob=left_lane_prob,
    edge_y=left_road_edge_y, edge_std=left_road_edge_std,
    path_y=path, default_half=lane_half_width_m, sign=-1.0,
    adjacent=adjacent_left,
  )
  right_y, right_conf, right_src = _pick_side(
    painted_y=right_lane_y, painted_prob=right_lane_prob,
    edge_y=right_road_edge_y, edge_std=right_road_edge_std,
    path_y=path, default_half=lane_half_width_m, sign=1.0,
    adjacent=adjacent_right,
  )

  # Keep a physically plausible corridor around the path.
  if left_y > path - 0.6:
    left_y = path - lane_half_width_m
    left_src = "model_path"
  if right_y < path + 0.6:
    right_y = path + lane_half_width_m
    right_src = "model_path"

  line_conf = line_confidence(left_lane_prob, right_lane_prob)
  laneless = line_conf < MIN_LINE_PROB

  lane_to_right = _lane_exists(
    painted_prob=right_lane_prob,
    painted_y=right_lane_y,
    outer_prob=outer_right_prob,
    outer_y=outer_right_y,
    edge_y=right_road_edge_y,
    edge_std=right_road_edge_std,
    adjacent=adjacent_right,
    path_y=path,
    sign=1.0,
  )
  lane_to_left = _lane_exists(
    painted_prob=left_lane_prob,
    painted_y=left_lane_y,
    outer_prob=outer_left_prob,
    outer_y=outer_left_y,
    edge_y=left_road_edge_y,
    edge_std=left_road_edge_std,
    adjacent=adjacent_left,
    path_y=path,
    sign=-1.0,
  )

  # Tesla LDW / side collision: corridor stays valid; features consume the flags.
  _ = can

  return CorridorEstimate(
    left_y=float(left_y),
    right_y=float(right_y),
    left_conf=float(left_conf),
    right_conf=float(right_conf),
    left_source=left_src,
    right_source=right_src,
    path_y=path,
    line_confidence=float(line_conf),
    laneless=bool(laneless),
    lane_to_left=bool(lane_to_left),
    lane_to_right=bool(lane_to_right),
    lateral_control_ok=True,
  )


def _lane_exists(
  *,
  painted_prob: float,
  painted_y: float | None,
  outer_prob: float,
  outer_y: float | None,
  edge_y: float | None,
  edge_std: float,
  adjacent: AdjacentVehicle | None,
  path_y: float,
  sign: float,
) -> bool:
  if painted_prob >= MIN_LINE_PROB and painted_y is not None and _finite(painted_y):
    if outer_prob >= MIN_LINE_PROB and outer_y is not None and _finite(outer_y):
      if abs(float(outer_y) - float(painted_y)) >= ADJACENT_LANE_MIN_WIDTH_M:
        return True
    if _edge_confident(edge_y, edge_std) and edge_y is not None:
      if abs(float(edge_y) - float(painted_y)) >= ADJACENT_LANE_MIN_WIDTH_M + 0.6:
        return True
  # Laneless fallbacks: outer line, wide road edge, or an adjacent vehicle track.
  if outer_prob >= WEAK_LINE_PROB and outer_y is not None and _finite(outer_y):
    if abs(float(outer_y) - path_y) >= DEFAULT_LANE_HALF_WIDTH_M + ADJACENT_LANE_MIN_WIDTH_M * 0.7:
      return True
  if _edge_confident(edge_y, edge_std) and edge_y is not None:
    if abs(float(edge_y) - path_y) >= DEFAULT_LANE_HALF_WIDTH_M + ADJACENT_LANE_MIN_WIDTH_M:
      return True
  if adjacent is not None and adjacent.confidence >= 0.5 and _finite(adjacent.y_m):
    if sign * (float(adjacent.y_m) - path_y) >= 2.0:
      return True
  return False


def opposite_clearance_m(corridor: CorridorEstimate, shift_right: bool) -> tuple[float, float]:
  """Distance from path to the opposite fused bound, and that bound's confidence."""
  if shift_right:
    dist = corridor.right_y - corridor.path_y
    return float(dist), float(corridor.right_conf)
  dist = corridor.path_y - corridor.left_y
  return float(dist), float(corridor.left_conf)


def decode_das_laneless_cues(
  das_status: dict | None = None,
  das_status2: dict | None = None,
  das_road: dict | None = None,
) -> CanLanelessCues:
  """Decode already-parsed Tesla DAS dictionaries (opendbc physical values)."""
  ldw = 0
  left_bsm = False
  right_bsm = False
  left_sc = False
  right_sc = False
  pp = None
  stop = None
  tl = 0
  valid = False

  if das_status:
    valid = True
    try:
      ldw = int(das_status.get("DAS_laneDepartureWarning", 0) or 0)
    except (TypeError, ValueError):
      ldw = 0
    left_bsm = bool(das_status.get("DAS_blindSpotRearLeft", 0))
    right_bsm = bool(das_status.get("DAS_blindSpotRearRight", 0))
    scw = int(das_status.get("DAS_sideCollisionWarning", 0) or 0)
    left_sc = scw in (1, 3)
    right_sc = scw in (2, 3)

  if das_status2:
    valid = True
    raw = das_status2.get("DAS_ppOffsetDesiredRamp")
    if _finite(raw):
      pp = float(raw or 0.0)

  if das_road:
    valid = True
    raw_stop = das_road.get("DAS_stopLineDist")
    if _finite(raw_stop):
      stop = float(raw_stop or 0.0)
    try:
      tl = int(das_road.get("DAS_trafficLightColor", 0) or 0)
    except (TypeError, ValueError):
      tl = 0

  return CanLanelessCues(
    lane_departure_warning=ldw,
    left_blindspot=left_bsm,
    right_blindspot=right_bsm,
    left_side_collision=left_sc,
    right_side_collision=right_sc,
    pp_offset_m=pp,
    stop_line_dist_m=stop,
    traffic_light_color=tl,
    valid=valid,
  )


def ldw_from_corridor(
  *,
  corridor: CorridorEstimate,
  left_lane_change_prob: float,
  right_lane_change_prob: float,
  camera_offset: float = 0.04,
  close_m: float = 1.08,
  desire_threshold: float = 0.1,
  can: CanLanelessCues | None = None,
) -> tuple[bool, bool]:
  """Lane-departure warning that falls back to the fused corridor / Tesla LDW."""
  left_close = corridor.left_y > -(close_m + camera_offset)
  right_close = corridor.right_y < (close_m - camera_offset)
  left = bool(left_lane_change_prob > desire_threshold and left_close and corridor.left_conf >= 0.30)
  right = bool(right_lane_change_prob > desire_threshold and right_close and corridor.right_conf >= 0.30)
  if can is not None and can.valid:
    if can.lane_departure_warning in (LDW_LEFT, LDW_LEFT_SEVERE):
      left = True
    if can.lane_departure_warning in (LDW_RIGHT, LDW_RIGHT_SEVERE):
      right = True
  return left, right
