"""Pure-Python OpenSCENARIO 1.0/1.1/1.2 (.xosc) importer for Heliora full simulator.

Parses standard ASAM OpenSCENARIO XML files (Entities, Init, Storyboard ManeuverGroups,
LaneChangeAction, SpeedAction, LongitudinalDistanceAction, EnvironmentAction) and converts
them into FullScenarioSpec objects runnable on MetaDrive, CARLA, or CPU controls backends.
"""
from __future__ import annotations

import pathlib
import xml.etree.ElementTree as ET
from typing import Any

from tools.heliora_sim.generator import (
  ActorConfig,
  EnvironmentConfig,
  FullScenarioSpec,
  PassCriteria,
  RoadConfig,
)
from tools.heliora_sim.physics import DEFAULT_LANE_WIDTH_M

MS_TO_KPH = 3.6


def _strip_ns(tag: str) -> str:
  return tag.split("}", 1)[-1] if "}" in tag else tag


def _find_all(root: ET.Element, name: str) -> list[ET.Element]:
  return [el for el in root.iter() if _strip_ns(el.tag) == name]


def _find_first(root: ET.Element, name: str) -> ET.Element | None:
  for el in root.iter():
    if _strip_ns(el.tag) == name:
      return el
  return None


def _parse_params(root: ET.Element) -> dict[str, str]:
  params: dict[str, str] = {}
  for pd in _find_all(root, "ParameterDeclaration"):
    n = pd.attrib.get("name")
    v = pd.attrib.get("value")
    if n and v is not None:
      params["$" + n] = v
  return params


def _resolve_val(raw: str | None, params: dict[str, str], default: float) -> float:
  if not raw:
    return default
  val = params.get(raw, raw)
  try:
    return float(val)
  except ValueError:
    return default


def load_xosc_file(path: str | pathlib.Path) -> FullScenarioSpec:
  """Parse a single OpenSCENARIO (.xosc) file into a FullScenarioSpec."""
  p = pathlib.Path(path)
  tree = ET.parse(p)
  root = tree.getroot()
  params = _parse_params(root)

  header = _find_first(root, "FileHeader")
  desc = (header.attrib.get("description") if header is not None else None) or f"Imported OpenSCENARIO: {p.name}"

  ego_name = "ego"
  entity_kinds: dict[str, tuple[str, float, float]] = {}
  for obj in _find_all(root, "ScenarioObject"):
    name = obj.attrib.get("name", "actor")
    veh = _find_first(obj, "Vehicle")
    ped = _find_first(obj, "Pedestrian")
    if name.lower() in ("ego", "hero", "ego_vehicle"):
      ego_name = name
    if ped is not None:
      entity_kinds[name] = ("pedestrian", 0.8, 0.7)
    elif veh is not None:
      vcat = veh.attrib.get("vehicleCategory", "car").lower()
      dims = _find_first(veh, "Dimensions")
      length = _resolve_val(dims.attrib.get("length") if dims is not None else None, params, 10.5 if "truck" in vcat else 4.6)
      width = _resolve_val(dims.attrib.get("width") if dims is not None else None, params, 2.4 if "truck" in vcat else 1.9)
      kind = "truck" if "truck" in vcat else "car"
      entity_kinds[name] = (kind, length, width)
    else:
      entity_kinds[name] = ("car", 4.6, 1.9)

  env_cfg = EnvironmentConfig()
  env_el = _find_first(root, "Environment")
  if env_el is not None:
    fog = _find_first(env_el, "Fog")
    if fog is not None:
      vr = _resolve_val(fog.attrib.get("visualRange"), params, 1000.0)
      env_cfg.visibility_m = vr
      if vr < 120.0:
        env_cfg.weather = "sandstorm"
      elif vr < 450.0:
        env_cfg.weather = "sand_haze"
    tod = _find_first(env_el, "TimeOfDay")
    if tod is not None:
      dt_str = tod.attrib.get("dateTime", "")
      if any(h in dt_str for h in ("T20:", "T21:", "T22:", "T23:", "T00:", "T01:")):
        env_cfg.weather = "night"
        env_cfg.ambient_lux = 0.08
      elif any(h in dt_str for h in ("T06:", "T17:", "T18:")):
        env_cfg.sun_glare_intensity = 0.65

  ego_speed_kph = 100.0
  ego_s = 0.0
  ego_lane = -1
  init_state: dict[str, dict[str, float]] = {}

  init_el = _find_first(root, "Init")
  if init_el is not None:
    for priv in _find_all(init_el, "Private"):
      eref = priv.attrib.get("entityRef", "")
      st = init_state.setdefault(eref, {"s": 0.0, "lane": -1.0, "offset": 0.0, "v_kph": 80.0})
      lp = _find_first(priv, "LanePosition")
      if lp is not None:
        st["s"] = _resolve_val(lp.attrib.get("s"), params, 0.0)
        st["lane"] = _resolve_val(lp.attrib.get("laneId"), params, -1.0)
        st["offset"] = _resolve_val(lp.attrib.get("offset"), params, 0.0)
      spd = _find_first(priv, "AbsoluteTargetSpeed")
      if spd is not None:
        st["v_kph"] = _resolve_val(spd.attrib.get("value"), params, 25.0) * MS_TO_KPH

  if ego_name in init_state:
    ego_s = init_state[ego_name]["s"]
    ego_lane = int(round(init_state[ego_name]["lane"]))
    ego_speed_kph = max(20.0, min(140.0, init_state[ego_name]["v_kph"]))

  actor_behaviors: dict[str, dict[str, Any]] = {}
  for mg in _find_all(root, "ManeuverGroup"):
    actors_el = _find_first(mg, "Actors")
    refs = [e.attrib.get("entityRef", "") for e in _find_all(actors_el, "EntityRef")] if actors_el is not None else []
    for ref in refs:
      if not ref or ref == ego_name:
        continue
      b = actor_behaviors.setdefault(ref, {"behavior": "constant", "trigger_t": 4.0, "dur": 3.0, "target_d": None, "target_v_kph": None})
      stc = _find_first(mg, "SimulationTimeCondition")
      if stc is not None:
        b["trigger_t"] = _resolve_val(stc.attrib.get("value"), params, 4.0)
      lca = _find_first(mg, "LaneChangeAction")
      if lca is not None:
        b["behavior"] = "cut_in"
        dyn = _find_first(lca, "LaneChangeActionDynamics")
        if dyn is not None:
          b["dur"] = max(1.0, _resolve_val(dyn.attrib.get("value"), params, 3.0))
        b["target_d"] = 0.0
      sa = _find_first(mg, "SpeedAction")
      if sa is not None:
        ats = _find_first(sa, "AbsoluteTargetSpeed")
        if ats is not None:
          tv = _resolve_val(ats.attrib.get("value"), params, 15.0) * MS_TO_KPH
          b["target_v_kph"] = tv
          if b["behavior"] == "constant":
            b["behavior"] = "hard_brake" if tv < init_state.get(ref, {}).get("v_kph", 80.0) else "pass_away"

  actors: list[ActorConfig] = []
  for name, (kind, length, width) in entity_kinds.items():
    if name == ego_name:
      continue
    st = init_state.get(name, {"s": ego_s + 35.0, "lane": float(ego_lane), "offset": 0.0, "v_kph": ego_speed_kph})
    rel_s = st["s"] - ego_s
    rel_d = (ego_lane - st["lane"]) * DEFAULT_LANE_WIDTH_M + st["offset"]
    beh = actor_behaviors.get(name, {})
    behavior = beh.get("behavior", "constant")
    if kind == "pedestrian":
      behavior = "cross_pedestrian"
    elif st["v_kph"] < 1.0 and behavior == "constant":
      behavior = "stalled"
      kind = "stalled_car"

    actors.append(ActorConfig(
      actor_id=name,
      kind=kind,
      s0=rel_s,
      d0=rel_d,
      v0_kph=st["v_kph"],
      length_m=length,
      width_m=width,
      behavior=behavior,
      trigger_t=float(beh.get("trigger_t", 4.0)),
      maneuver_duration_s=float(beh.get("dur", 3.0)),
      target_d=float(beh["target_d"]) if beh.get("target_d") is not None else (-rel_d if kind == "pedestrian" else rel_d),
      target_v_kph=float(beh["target_v_kph"]) if beh.get("target_v_kph") is not None else st["v_kph"],
    ))

  return FullScenarioSpec(
    scenario_id=f"xosc_{p.stem}",
    category="openscenario",
    seed=abs(hash(p.stem)) % (2**31 - 1),
    description=desc,
    duration_s=18.0,
    v_cruise_kph=ego_speed_kph,
    road=RoadConfig(road_type="uae_highway", num_lanes=4, length_m=1600.0, speed_limit_kph=ego_speed_kph),
    env=env_cfg,
    actors=actors,
    criteria=PassCriteria(max_lat_dev_pass_m=0.45, min_gap_pass_m=3.0 if actors else None),
    tags=["openscenario", p.stem],
    source="openscenario",
  )


def load_xosc_directory(directory: str | pathlib.Path) -> list[FullScenarioSpec]:
  d = pathlib.Path(directory)
  if not d.exists():
    return []
  return [load_xosc_file(p) for p in sorted(d.glob("*.xosc"))]
