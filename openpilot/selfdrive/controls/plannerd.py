#!/usr/bin/env python3
from opendbc.car.structs import car
from openpilot.common.params import Params
from openpilot.common.realtime import Priority, config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.controls.lib.ldw import LaneDepartureWarning
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.controls.lib.heliora_detector.cones import CONE_MODEL_NAME
from openpilot.selfdrive.heliora.speed_bump_vision import SeenBump
from openpilot.selfdrive.heliora.stop_signs import SeenSign
import openpilot.cereal.messaging as messaging


def new_bumps(sm) -> tuple[list[SeenBump] | None, float]:
  """The bumps in a camera result that arrived since the last cycle, and how long ago its frame was taken."""
  if not sm.updated['helioraSpeedBumps'] or not sm['helioraSpeedBumps'].available:
    return None, 0.0
  msg = sm['helioraSpeedBumps']
  age = max(0.0, (sm.logMonoTime['modelV2'] - msg.timestampSof) * 1e-9)
  return [SeenBump(b.distance, b.yLeft, b.yRight, b.prob) for b in msg.bumps], age


def new_signs(sm) -> tuple[list[SeenSign] | None, float]:
  """The same for stop signs."""
  if not sm.updated['helioraObjectTracks'] or not sm['helioraObjectTracks'].available:
    return None, 0.0
  msg = sm['helioraObjectTracks']
  if msg.modelName == CONE_MODEL_NAME:
    return None, 0.0  # it looked only for cones, so a sign that is missing was not missed
  age = max(0.0, (sm.logMonoTime['modelV2'] - sm.logMonoTime['helioraObjectTracks']) * 1e-9) + msg.frameAgeMs * 1e-3
  return [SeenSign(s.distance, s.right, s.aspect, s.prob, s.red, s.corners, str(s.kind)) for s in msg.stopSigns], age


def add_road_scan(sm, planner: LongitudinalPlanner) -> None:
  edges = sm['helioraRoadEdges']
  if sm.updated['helioraRoadEdges'] and edges.available:
    age = max(0.0, (sm.logMonoTime['modelV2'] - edges.timestampSof) * 1e-9)
    planner.free_road.add_scan(edges.distances, edges.left, edges.right, edges.clearTo, edges.blockedByObject, age, sm['carState'].vEgo)


def main():
  config_realtime_process(6, Priority.CTRL_LOW)

  cloudlog.info("plannerd is waiting for CarParams")
  params = Params()
  CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)
  cloudlog.info("plannerd got CarParams: %s", CP.brand)

  ldw = LaneDepartureWarning()
  longitudinal_planner = LongitudinalPlanner(CP)
  pm = messaging.PubMaster(['longitudinalPlan', 'driverAssistance'])
  # Detector tracks, multicam, nav, and GPS are optional on stock logs and replay.
  sm_socks = ['carControl', 'carState', 'controlsState', 'radarState', 'modelV2', 'selfdriveState',
              'vehicleParameters', 'helioraObjectTracks', 'navInstruction', 'gpsLocation',
              'gpsLocationExternal', 'driverMonitoringState', 'helioraSpeedBumps', 'helioraRoadEdges', 'helioraSiren', 'helioraVisibility']
  ignore_opt = ['helioraObjectTracks', 'navInstruction', 'gpsLocation', 'gpsLocationExternal', 'driverMonitoringState',
                'helioraSpeedBumps', 'helioraRoadEdges', 'helioraSiren', 'helioraVisibility']
  try:
    from openpilot.cereal.services import SERVICE_LIST
    if 'helioraMultiCamState' in SERVICE_LIST:
      sm_socks.append('helioraMultiCamState')
      ignore_opt.append('helioraMultiCamState')
  except Exception:
    pass
  sm = messaging.SubMaster(
    sm_socks, poll='modelV2',
    ignore_alive=ignore_opt, ignore_avg_freq=ignore_opt, ignore_valid=ignore_opt,
  )

  while True:
    sm.update()
    if sm.updated['modelV2']:
      extra_lead = None
      rear_cross_decel = 0.0
      try:
        cutin_enabled = params.get_bool("HelioraCutInLead")
        rear_enabled = params.get_bool("HelioraRearCross")
        multicam_on = params.get_bool("HelioraMultiCam")
      except Exception:
        cutin_enabled = rear_enabled = multicam_on = False
      if multicam_on and 'helioraMultiCamState' in sm.data and sm.seen.get('helioraMultiCamState', False):
        mc = sm['helioraMultiCamState']
        age_ms = max(0.0, (sm.logMonoTime['modelV2'] - sm.logMonoTime['helioraMultiCamState']) / 1e6) if sm.logMonoTime['helioraMultiCamState'] else 1e9
        if mc.active and age_ms < 200.0:
          if cutin_enabled and getattr(mc, 'cutInPresent', False):
            from types import SimpleNamespace
            extra_lead = SimpleNamespace(
              present=True,
              dRel=float(mc.cutInDRelM),
              yRel=0.0,
              vLead=float(mc.cutInVLeadMps),
              vRel=float(mc.cutInVLeadMps) - float(sm['carState'].vEgo),
              vLeadK=float(mc.cutInVLeadMps),
              aLeadK=0.0,
              aLeadTau=1.5,
              modelProb=float(getattr(mc, 'cutInConfidence', 0.6)),
              radar=False,
              radarTrackId=-2,
            )
            # Never inject a farther lead than stock leadOne
            if sm['radarState'].leadOne.present and extra_lead.dRel >= sm['radarState'].leadOne.dRel - 0.5:
              extra_lead = None
          if rear_enabled and getattr(mc, 'rearCrossActive', False) and sm['carState'].vEgo < 3.0:
            rear_cross_decel = -0.6
      speed_limit_mps = None
      if 'helioraMultiCamState' in sm.data and sm.seen.get('helioraMultiCamState', False):
        mc_lim = sm['helioraMultiCamState']
        age_lim_ms = max(0.0, (sm.logMonoTime['modelV2'] - sm.logMonoTime['helioraMultiCamState']) / 1e6) if sm.logMonoTime['helioraMultiCamState'] else 1e9
        if getattr(mc_lim, 'canVisionActive', False) and age_lim_ms < 500.0:
          lim_kph = float(getattr(mc_lim, 'resolvedSpeedLimitKph', 0.0) or 0.0)
          if lim_kph > 0.0:
            speed_limit_mps = lim_kph / 3.6
      longitudinal_planner.extra_lead = extra_lead
      longitudinal_planner.rear_cross_decel = rear_cross_decel
      longitudinal_planner.speed_limit_mps = speed_limit_mps
      longitudinal_planner.seen_bumps, longitudinal_planner.seen_bumps_age = new_bumps(sm)
      longitudinal_planner.seen_signs, longitudinal_planner.seen_signs_age = new_signs(sm)
      add_road_scan(sm, longitudinal_planner)
      longitudinal_planner.update(sm)
      longitudinal_planner.publish(sm, pm)

      ldw.update(sm.frame, sm['modelV2'], sm['carState'], sm['carControl'])
      msg = messaging.new_message('driverAssistance')
      msg.valid = sm.all_checks()
      msg.driverAssistance.leftLaneDeparture = ldw.left
      msg.driverAssistance.rightLaneDeparture = ldw.right
      pm.send('driverAssistance', msg)


if __name__ == "__main__":
  main()
