#!/usr/bin/env python3
import os
from typing import Any, cast

import numpy as np
import requests

import openpilot.cereal.messaging as messaging
from openpilot.common.api import API_HOST, Api
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.route import along_path, cumulative_distance, local_meters

REROUTE_DISTANCE = 25
MANEUVER_TRANSITION_THRESHOLD = 10
REROUTE_COUNTER_MIN = 3
ROUTE_RESEND_PERIOD = 10  # updates (seconds); a restarted mapsd gets the route within this
RECOMPUTE_HOLD = 10  # updates (seconds) between route requests


def set_banner(instruction, banners, distance_to_maneuver):
  """Fill the banner fields from the banner to show now: the last one still ahead of the ego, else the first."""
  if not banners:
    return
  banner = next((b for b in reversed(banners) if distance_to_maneuver < b['distanceAlongGeometry']), banners[0])
  instruction.showFull = distance_to_maneuver < banner['distanceAlongGeometry']
  primary = banner['primary']
  instruction.maneuverPrimaryText = primary.get('text') or ''
  instruction.maneuverType = primary.get('type') or ''
  instruction.maneuverModifier = primary.get('modifier') or ''
  if banner.get('secondary') is not None:
    instruction.maneuverSecondaryText = banner['secondary']['text']
  set_lanes(instruction, banner.get('sub'))


LANE_DIRECTIONS = {'left': 'left', 'sharp left': 'left', 'uturn': 'left', 'slight left': 'slightLeft', 'straight': 'straight',
                   'slight right': 'slightRight', 'right': 'right', 'sharp right': 'right'}


def set_lanes(instruction, sub):
  """Lane guidance, left to right, from the banner's sub instruction."""
  lanes = []
  for component in (sub or {}).get('components') or []:
    if component.get('type') != 'lane':
      continue
    lane = {'active': bool(component.get('active')), 'directions': [LANE_DIRECTIONS.get(d, 'none') for d in component.get('directions') or []]}
    if component.get('active_direction') is not None:
      lane['activeDirection'] = LANE_DIRECTIONS.get(component['active_direction'], 'none')
    lanes.append(lane)
  instruction.lanes = lanes


ROUNDABOUT_TYPES = ('roundabout', 'rotary')
ROUNDABOUT_EXIT_TYPES = ('exit roundabout', 'exit rotary')
ROUNDABOUT_HEADING_M = 50.0  # the road bends right before the entry and after the exit, so look past that


def _chord_heading(geometry, from_end):
  """Compass heading in degrees over the first or last stretch of a (longitude, latitude) path."""
  path = np.asarray(geometry, dtype=np.float64)
  if from_end:
    path = path[::-1]
  local = local_meters(path, path[0])
  reached = np.flatnonzero(np.linalg.norm(local, axis=1) >= ROUNDABOUT_HEADING_M)
  far = local[reached[0]] if len(reached) else local[-1]
  if not np.any(far):
    return None
  east, north = -far if from_end else far
  return float(np.degrees(np.arctan2(east, north)))


def roundabout_modifier(before, after, degrees=None):
  """
  Direction through a roundabout, from the roads before and after it, else from the banner's exit angle (180 is straight on).
  Mapbox's own modifier is only the direction of the entry, which is to the right for every exit.
  """
  into = _chord_heading(before, True) if before is not None else None
  out = _chord_heading(after, False) if after is not None else None
  if into is not None and out is not None:
    turn = (out - into + 540.0) % 360.0 - 180.0  # right is positive
  elif degrees is not None:
    turn = (180.0 - float(degrees) + 540.0) % 360.0 - 180.0
  else:
    return None
  if turn < -135.0 or turn > 160.0:  # a first exit can bend back sharply, but only a U-turn comes back on the left
    return 'uturn'
  if abs(turn) <= 45.0:
    return 'straight'
  return 'right' if turn > 0.0 else 'left'


def set_roundabout(instruction, route, geometry, step_idx, banners):
  """Correct the banner for a roundabout ahead, or for the exit when the car is inside one."""
  if step_idx + 1 >= len(route):
    return
  upcoming = route[step_idx + 1]
  mtype = (upcoming.get('maneuver') or {}).get('type')
  if mtype in ROUNDABOUT_EXIT_TYPES:
    instruction.maneuverType, instruction.maneuverModifier = mtype, 'right'
    instruction.lanes = []
    return
  if mtype not in ROUNDABOUT_TYPES:
    return
  has_exit = step_idx + 2 < len(route) and (route[step_idx + 2].get('maneuver') or {}).get('type') in ROUNDABOUT_EXIT_TYPES
  degrees = next((b['primary']['degrees'] for b in banners if b['primary'].get('degrees') is not None), None)
  modifier = roundabout_modifier(geometry[step_idx], geometry[step_idx + 2] if has_exit else None, degrees)
  instruction.maneuverType = mtype
  if modifier is not None:
    instruction.maneuverModifier = modifier
  if not len(instruction.lanes):
    # The banner lists the lanes only shortly before the roundabout. The car needs them early enough to change lane.
    lanes = (upcoming.get('intersections') or [{}])[0].get('lanes') or []
    set_lanes(instruction, {'components': [{'type': 'lane', 'active': ln.get('valid'), 'directions': ln.get('indications')} for ln in lanes]})


class RouteEngine:
  def __init__(self, sm, pm, params=None):
    self.sm = sm
    self.pm = pm
    self.params = params if params is not None else Params()

    self.last_position = None  # (longitude, latitude)
    self.last_bearing = None

    self.nav_destination = None
    self.step_idx = None
    self.route = None
    self.route_geometry = None  # an (n, 2) array of (longitude, latitude) per step

    self.recompute_hold = 0
    self.reroute_counter = 0

    self.mapbox_token = os.environ.get("MAPBOX_TOKEN")
    self.api = Api(self.params.get("DongleId")) if self.mapbox_token is None else None
    self.mapbox_host = "https://api.mapbox.com" if self.mapbox_token is not None else API_HOST.rstrip('/') + '/v1/nav'

  def update(self):
    self.sm.update(0)

    source = latest_gps_source(self.sm)
    if source is not None:
      gps = self.sm[source]
      self.last_position, self.last_bearing = (gps.longitude, gps.latitude), gps.bearingDeg
    route = self.route
    try:
      self.recompute_route(gps_ok=source is not None)
      self.send_instruction()
    except Exception:
      cloudlog.exception("navd.failed_to_compute")
    # mapsd dedupes repeats, so a periodic resend is how a restarted mapsd gets the route
    if self.route is not route or self.sm.frame % ROUTE_RESEND_PERIOD == 0:
      self.send_route()

  def recompute_route(self, gps_ok: bool):
    if self.last_position is None:
      return

    destination = self.params.get("NavDestination")
    if destination is None:
      self.clear_route()
      self.recompute_hold = 0
      return
    new_destination = (destination['longitude'], destination['latitude'])

    # Don't recompute when GPS drifts in tunnels
    if not gps_ok and self.step_idx is not None:
      return

    self.recompute_hold -= 1
    if (self.should_recompute() or new_destination != self.nav_destination) and self.recompute_hold <= 0:
      self.recompute_hold = RECOMPUTE_HOLD
      self.calculate_route(new_destination)
      self.reroute_counter = 0

  def calculate_route(self, destination):
    assert self.last_position is not None
    cloudlog.warning(f"Calculating route {self.last_position} -> {destination}")
    self.nav_destination = destination

    lang = self.params.get('LanguageSetting')
    if lang is not None:
      lang = lang.replace('main_', '')

    token = self.mapbox_token
    if self.api is not None:
      token = self.api.get_token()

    params = {
      'access_token': token,
      'geometries': 'geojson',
      'overview': 'full',
      'steps': 'true',
      'banner_instructions': 'true',
      'roundabout_exits': 'true',  # a step of its own for the exit, to signal for it
      'alternatives': 'false',
      'language': lang,
    }
    if self.last_bearing is not None:
      params['bearings'] = f"{(self.last_bearing + 360) % 360:.0f},90;"

    coords_str = ';'.join(f'{lon},{lat}' for lon, lat in (self.last_position, destination))
    url = self.mapbox_host + '/directions/v5/mapbox/driving-traffic/' + coords_str
    try:
      resp = requests.get(url, params=params, timeout=10)
      if resp.status_code != 200:
        cloudlog.event("API request failed", status_code=resp.status_code, text=resp.text, error=True)
      resp.raise_for_status()

      r = resp.json()
      if len(r['routes']):
        self.route = r['routes'][0]['legs'][0]['steps']
        self.route_geometry = [np.array(step['geometry']['coordinates'], dtype=np.float64).reshape((-1, 2)) for step in self.route]
        self.step_idx = 0
      else:
        cloudlog.warning("Got empty route response")
        if not self._apply_offline_route(destination):
          self.clear_route()

    except requests.exceptions.RequestException:
      cloudlog.exception("failed to get route")
      if not self._apply_offline_route(destination):
        self.clear_route()

  def _apply_offline_route(self, destination) -> bool:
    """OSM-derived UAE graph fallback when Mapbox / comma nav is unreachable."""
    try:
      from openpilot.selfdrive.heliora.offline_nav import UAEOfflineRouter, maneuver_legs
      if self.last_position is None:
        return False
      lon, lat = self.last_position
      dest_lon, dest_lat = destination
      plan = UAEOfflineRouter().route(lat, lon, dest_lat, dest_lon)
      if not plan.valid:
        return False
      steps = []
      geoms = []
      for leg, maneuver in maneuver_legs(plan):
        # As in a Mapbox step, the banner is for the maneuver at the end of the leg.
        points = [point for step in leg for point in ((step.lat, step.lon), *step.shape)]
        geom = np.array([(lon, lat) for lat, lon in (*points, (maneuver.lat, maneuver.lon))], dtype=np.float64)
        distance = float(cumulative_distance(geom)[-1])  # as measured by along_path, so the step ends at its maneuver
        steps.append({
          "distance": distance,
          "duration": sum(p.duration_s for p in leg),
          "geometry": {"coordinates": geom.tolist()},
          "bannerInstructions": [{
            "distanceAlongGeometry": distance,
            "primary": {"text": maneuver.instruction, "type": maneuver.maneuver_type, "modifier": maneuver.maneuver_modifier},
          }],
        })
        geoms.append(geom)
      # Mapbox ends with an empty arrival step
      end = plan.steps[-1]
      geoms.append(np.array([(end.lon, end.lat)] * 2, dtype=np.float64))
      steps.append({"distance": 0.0, "duration": 0.0, "geometry": {"coordinates": geoms[-1].tolist()}, "bannerInstructions": []})
      self.route = steps
      self.route_geometry = geoms
      self.step_idx = 0
      cloudlog.warning("Heliora offline UAE route applied")
      return True
    except Exception:
      cloudlog.exception("Heliora offline route failed")
      return False

  def send_instruction(self):
    msg = messaging.new_message('navInstruction', valid=True)

    if self.step_idx is None:
      msg.valid = False
      self.pm.send('navInstruction', msg)
      return

    assert self.route is not None and self.route_geometry is not None and self.last_position is not None
    step = cast(dict[str, Any], self.route[self.step_idx])
    along_geometry, _ = along_path(self.route_geometry[self.step_idx], self.last_position)
    distance_to_maneuver_along_geometry = float(step['distance']) - along_geometry

    # Banner instructions are for the following maneuver step, don't use empty last step
    banner_step = step
    banners = banner_step.get('bannerInstructions') or []
    if not len(banners) and self.step_idx == len(self.route) - 1:
      banner_step = cast(dict[str, Any], self.route[max(self.step_idx - 1, 0)])
      banners = banner_step.get('bannerInstructions') or []

    # Current instruction
    msg.navInstruction.maneuverDistance = distance_to_maneuver_along_geometry
    set_banner(msg.navInstruction, banners, distance_to_maneuver_along_geometry)
    set_roundabout(msg.navInstruction, self.route, self.route_geometry, self.step_idx, banners)

    # Total remaining distance and time: the rest of this step, then every step after it
    remaining = 1.0 - along_geometry / max(float(step['distance']), 1.0)
    future = [cast(dict[str, Any], s) for s in self.route[self.step_idx + 1:]]
    msg.navInstruction.distanceRemaining = float(step['distance']) * remaining + sum(float(s['distance']) for s in future)
    msg.navInstruction.timeRemaining = float(step['duration']) * remaining + sum(float(s['duration']) for s in future)

    self.pm.send('navInstruction', msg)

    # Transition to next route segment
    if distance_to_maneuver_along_geometry < -MANEUVER_TRANSITION_THRESHOLD:
      if self.step_idx + 1 < len(self.route):
        self.step_idx += 1
        self.recompute_hold = 0
      else:
        cloudlog.warning("Destination reached")

        # Clear route if driving away from destination
        if np.linalg.norm(local_meters(self.last_position, self.nav_destination)) > REROUTE_DISTANCE:
          self.params.remove("NavDestination")
          self.clear_route()

  def send_route(self):
    coords = np.concatenate(self.route_geometry) if self.route_geometry is not None else np.empty((0, 2))
    msg = messaging.new_message('navRoute', valid=True)
    msg.navRoute.coordinates = [{'longitude': lon, 'latitude': lat} for lon, lat in coords.tolist()]
    self.pm.send('navRoute', msg)

  def clear_route(self):
    self.route = None
    self.route_geometry = None
    self.step_idx = None
    self.nav_destination = None

  def should_recompute(self):
    if self.step_idx is None:
      return True

    assert self.route is not None and self.route_geometry is not None and self.last_position is not None
    # Don't recompute in last segment, assume destination is reached
    if self.step_idx == len(self.route) - 1:
      return False

    # TODO: Check for going wrong way in segment
    if along_path(self.route_geometry[self.step_idx], self.last_position)[1] > REROUTE_DISTANCE:
      self.reroute_counter += 1
    else:
      self.reroute_counter = 0
    return self.reroute_counter > REROUTE_COUNTER_MIN


def main():
  pm = messaging.PubMaster(['navInstruction', 'navRoute'])
  sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal'])

  rk = Ratekeeper(1.0)
  route_engine = RouteEngine(sm, pm)
  while True:
    route_engine.update()
    rk.keep_time()


if __name__ == "__main__":
  main()
