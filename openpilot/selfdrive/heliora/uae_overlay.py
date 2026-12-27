"""
Heliora UAE onroad HUD overlay (passive / display only).

Draws the speed limit recognized by the Tesla (km/h, published by card as HelioraUAESpeedLimitKph)
as a Vienna-style red-ring sign, and an advisory "keep right" hint on highways when the car is well
below the posted limit while a lane exists to its right. Never commands steering or lane changes.
"""
from __future__ import annotations

import time

import raylib_nb as rl

from openpilot.common.params import Params
from openpilot.selfdrive.heliora.uae import AdvisoryDebounce, keep_right_advisory, lane_exists_to_right, over_speed_limit
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached

PARAM_REFRESH_S = 0.5

WHITE = rl.Color(255, 255, 255, 235)
BLACK = rl.Color(20, 20, 20, 255)
RED = rl.Color(220, 30, 30, 255)
RED_OVER = rl.Color(255, 60, 60, 255)
HINT_BG = rl.Color(0, 0, 0, 150)


class UAEOverlay:
  def __init__(self):
    self.params = Params()
    self.enabled = True
    self.limit_kph = 0
    self._last_read = 0.0
    self._debounce = AdvisoryDebounce()
    self._font_bold = gui_app.font(FontWeight.BOLD)
    self._font_medium = gui_app.font(FontWeight.MEDIUM)

  def _refresh(self) -> None:
    now = time.monotonic()
    if now - self._last_read < PARAM_REFRESH_S:
      return
    self._last_read = now
    try:
      self.enabled = self.params.get_bool("HelioraUAE")
      lim = self.params.get("HelioraUAESpeedLimitKph", return_default=True)
      fused = self.params.get("HelioraUAEFusedLimitKph", return_default=True)
      can_lim = int(lim) if lim is not None else 0
      fused_lim = int(fused) if fused is not None else 0
      # Prefer the fused CAN+camera+map limit when the opt-in detector has published one.
      if self.params.get_bool("HelioraUAESignDetector") and fused_lim > 0:
        self.limit_kph = min(can_lim, fused_lim) if can_lim > 0 else fused_lim
      else:
        self.limit_kph = can_lim
    except Exception:
      self.enabled = False
      self.limit_kph = 0

  def _keep_right(self) -> bool:
    sm = ui_state.sm
    raw = False
    try:
      if self.limit_kph > 0 and ui_state.started and sm.valid['modelV2'] and sm.valid['carState']:
        model = sm['modelV2']
        cs = sm['carState']
        probs = list(model.laneLineProbs)
        ys = [float(ll.y[0]) if len(ll.y) else 0.0 for ll in model.laneLines]
        edge = float(model.roadEdges[1].y[0]) if len(model.roadEdges) > 1 and len(model.roadEdges[1].y) else None
        edge_std = float(model.roadEdgeStds[1]) if len(model.roadEdgeStds) > 1 else None
        path_y = float(model.position.y[0]) if len(model.position.y) else 0.0
        adj_y = None
        if len(model.leadsV3) and model.leadsV3[0].prob > 0.5 and len(model.leadsV3[0].y):
          # Lead slightly to the right of the path can indicate a right-hand lane on unmarked roads.
          lead_y = float(model.leadsV3[0].y[0])
          if lead_y > 1.2:
            adj_y = lead_y
        lane_right = lane_exists_to_right(probs, ys, edge, road_edge_std=edge_std, path_y0=path_y, adjacent_right_y=adj_y)
        raw = keep_right_advisory(float(self.limit_kph), float(cs.vEgo), lane_right, bool(cs.leftBlinker), bool(cs.rightBlinker))
    except Exception:
      raw = False
    return self._debounce.update(raw, time.monotonic())

  def render(self, rect: rl.Rectangle, scale: float = 1.0) -> None:
    self._refresh()
    if not self.enabled or not ui_state.started:
      return

    if self.limit_kph > 0:
      radius = 46.0 * scale
      cx = rect.x + rect.width - radius - 24.0 * scale
      cy = rect.y + radius + 24.0 * scale
      over = False
      try:
        over = over_speed_limit(float(ui_state.sm['carState'].vEgo), float(self.limit_kph))
      except Exception:
        pass
      rl.draw_circle(int(cx), int(cy), radius, RED_OVER if over else RED)
      rl.draw_circle(int(cx), int(cy), radius * 0.78, WHITE)
      txt = str(int(self.limit_kph))
      size = int((40 if len(txt) < 3 else 32) * scale)
      ts = measure_text_cached(self._font_bold, txt, size)
      rl.draw_text_ex(self._font_bold, txt, rl.Vector2(cx - ts.x / 2, cy - ts.y / 2), size, 0, BLACK)
      unit = "km/h"
      us = int(18 * scale)
      uts = measure_text_cached(self._font_medium, unit, us)
      rl.draw_text_ex(self._font_medium, unit, rl.Vector2(cx - uts.x / 2, cy + radius + 4 * scale), us, 0, WHITE)

    fsd_hint = ""
    try:
      if self.params.get_bool("HelioraFSD"):
        raw = self.params.get("HelioraFSDAdvisory", return_default=True)
        fsd_hint = raw.decode() if isinstance(raw, (bytes, bytearray)) else str(raw or "")
    except Exception:
      fsd_hint = ""
    if fsd_hint:
      hint = fsd_hint
      hs = int(30 * scale)
      hts = measure_text_cached(self._font_bold, hint, hs)
      hx = rect.x + rect.width / 2 - hts.x / 2
      hy = rect.y + rect.height - hts.y - 30 * scale
      rl.draw_rectangle_rounded(rl.Rectangle(hx - 14 * scale, hy - 8 * scale, hts.x + 28 * scale, hts.y + 16 * scale),
                                0.4, 8, HINT_BG)
      rl.draw_text_ex(self._font_bold, hint, rl.Vector2(hx, hy), hs, 0, WHITE)
    elif self._keep_right():
      hint = "Keep right: slow in a left lane"
      hs = int(30 * scale)
      hts = measure_text_cached(self._font_bold, hint, hs)
      hx = rect.x + rect.width / 2 - hts.x / 2
      hy = rect.y + rect.height - hts.y - 30 * scale
      rl.draw_rectangle_rounded(rl.Rectangle(hx - 14 * scale, hy - 8 * scale, hts.x + 28 * scale, hts.y + 16 * scale),
                                0.4, 8, HINT_BG)
      rl.draw_text_ex(self._font_bold, hint, rl.Vector2(hx, hy), hs, 0, WHITE)
