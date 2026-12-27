from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.common.constants import CV
from openpilot.selfdrive.heliora.laneless import fuse_corridor, ldw_from_corridor


CAMERA_OFFSET = 0.04
LDW_MIN_SPEED = 31 * CV.MPH_TO_MS
LANE_DEPARTURE_THRESHOLD = 0.1

class LaneDepartureWarning:
  def __init__(self):
    self.left = False
    self.right = False
    self.last_blinker_frame = 0

  def update(self, frame, modelV2, CS, CC):
    if CS.leftBlinker or CS.rightBlinker:
      self.last_blinker_frame = frame

    recent_blinker = (frame - self.last_blinker_frame) * DT_MDL < 5.0  # 5s blinker cooldown
    ldw_allowed = CS.vEgo > LDW_MIN_SPEED and not recent_blinker and not CC.latActive

    desire_prediction = modelV2.meta.desirePrediction
    if len(desire_prediction) and ldw_allowed:
      l_lane_change_prob = desire_prediction[log.Desire.laneChangeLeft]
      r_lane_change_prob = desire_prediction[log.Desire.laneChangeRight]

      lane_lines = modelV2.laneLines
      left_y = float(lane_lines[1].y[0]) if len(lane_lines) > 2 and len(lane_lines[1].y) else None
      right_y = float(lane_lines[2].y[0]) if len(lane_lines) > 2 and len(lane_lines[2].y) else None
      left_prob = float(modelV2.laneLineProbs[1]) if len(modelV2.laneLineProbs) > 2 else 0.0
      right_prob = float(modelV2.laneLineProbs[2]) if len(modelV2.laneLineProbs) > 2 else 0.0
      left_edge = float(modelV2.roadEdges[0].y[0]) if len(modelV2.roadEdges) > 1 and len(modelV2.roadEdges[0].y) else None
      right_edge = float(modelV2.roadEdges[1].y[0]) if len(modelV2.roadEdges) > 1 and len(modelV2.roadEdges[1].y) else None
      left_std = float(modelV2.roadEdgeStds[0]) if len(modelV2.roadEdgeStds) > 1 else 1e6
      right_std = float(modelV2.roadEdgeStds[1]) if len(modelV2.roadEdgeStds) > 1 else 1e6
      path_y = float(modelV2.position.y[0]) if len(modelV2.position.y) else 0.0
      corridor = fuse_corridor(
        left_lane_y=left_y, left_lane_prob=left_prob,
        right_lane_y=right_y, right_lane_prob=right_prob,
        left_road_edge_y=left_edge, left_road_edge_std=left_std,
        right_road_edge_y=right_edge, right_road_edge_std=right_std,
        path_y=path_y,
      )
      self.left, self.right = ldw_from_corridor(
        corridor=corridor,
        left_lane_change_prob=float(l_lane_change_prob),
        right_lane_change_prob=float(r_lane_change_prob),
        camera_offset=CAMERA_OFFSET,
        desire_threshold=LANE_DEPARTURE_THRESHOLD,
      )
    else:
      self.left, self.right = False, False

  @property
  def warning(self) -> bool:
    return bool(self.left or self.right)
