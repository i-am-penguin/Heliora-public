"""Procedural scenario generator for Heliora full-coverage simulation (1,000s of scenarios).

Produces deterministic, JSON-serializable FullScenarioSpec objects covering:
  1. uae_highway_multilane  (5-6 lanes, 100-140 km/h, Salik/overhead gantries)
  2. curved_roads_and_ramps (R=80-900 m, S-curves, highway interchanges)
  3. roundabouts            (UAE multi-lane roundabouts R=22-45 m)
  4. adjacent_crowding      (left/right/both-boxed/heavy truck lateral buffer tests)
  5. aggressive_cut_ins     (short-gap UAE lane cutters + braking)
  6. stalled_and_lead_braking (stalled cars in lane/shoulder, emergency braking, stop-and-go)
  7. pedestrians_and_urban  (crosswalk/roadside pedestrians, low-speed urban)
  8. construction_zones     (coned lane closures, narrowed lanes, lateral shift)
  9. sand_haze_night_glare  (sandstorms, haze, night, low-sun glare)
 10. lane_marking_wear      (faded/sand-covered/missing lane markings)
 11. mount_tilt_offset_sweep (systematic pitch/yaw/roll/lateral-offset sweeps)
 12. compound_edge_cases    (multi-stressor combinations)
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any

from tools.heliora_sim.physics import (
  DEFAULT_LANE_WIDTH_M,
  Road,
  RoadSegment,
  TrafficActor,
  make_curve_road,
  make_roundabout_road,
  make_straight_road,
)

KPH_TO_MS = 1.0 / 3.6

CATEGORIES: tuple[str, ...] = (
  "uae_highway_multilane",
  "curved_roads_and_ramps",
  "roundabouts",
  "adjacent_crowding",
  "aggressive_cut_ins",
  "stalled_and_lead_braking",
  "pedestrians_and_urban",
  "construction_zones",
  "sand_haze_night_glare",
  "lane_marking_wear",
  "mount_tilt_offset_sweep",
  "compound_edge_cases",
)


@dataclass
class RoadConfig:
  road_type: str = "straight"  # straight | curve | s_curve | uae_highway | roundabout | construction_zone
  num_lanes: int = 3
  lane_width_m: float = DEFAULT_LANE_WIDTH_M
  length_m: float = 1200.0
  curve_radius_m: float = 450.0
  curve_direction: int = 1  # +1 left, -1 right
  curve_angle_deg: float = 45.0
  roundabout_radius_m: float = 30.0
  gantry_positions_m: list[float] = field(default_factory=list)
  construction_zone_s: list[float] = field(default_factory=list)  # [s_start, s_end]
  construction_shift_m: float = 0.0
  speed_limit_kph: float = 100.0


@dataclass
class EnvironmentConfig:
  weather: str = "clear"  # clear | sand_haze | sandstorm | night | dawn_glare | sunset_glare | desert_fog
  visibility_m: float = 1000.0
  sun_glare_intensity: float = 0.0  # 0.0 .. 1.0
  lane_marking_wear: float = 0.0  # 0.0 (crisp) .. 0.95 (almost gone / sand covered)
  ambient_lux: float = 1.0  # 0.05 (night) .. 1.0 (bright UAE noon)


@dataclass
class MountConfig:
  pitch_deg: float = 0.0
  yaw_deg: float = 0.0
  roll_deg: float = 0.0
  lateral_offset_m: float = 0.0  # + = right of center
  height_m: float = 1.22


@dataclass
class ActorConfig:
  actor_id: str
  kind: str = "car"  # car | truck | suv | pedestrian | stalled_car | cone_barrier
  s0: float = 30.0
  d0: float = 0.0
  v0_kph: float = 100.0
  length_m: float = 4.6
  width_m: float = 1.90
  behavior: str = "constant"  # constant | pass_away | cut_in | hard_brake | stop_and_go | stalled | cross_pedestrian | drift_close
  trigger_t: float = 4.0
  maneuver_duration_s: float = 3.0
  target_d: float = 0.0
  target_v_kph: float = 100.0
  decel_mps2: float = 3.0


@dataclass
class PassCriteria:
  max_lat_dev_pass_m: float = 0.40
  min_gap_pass_m: float | None = None
  max_lat_jerk_pass_mps3: float = 5.0
  allow_lane_departure: bool = False


@dataclass
class FullScenarioSpec:
  scenario_id: str
  category: str
  seed: int
  description: str
  duration_s: float = 18.0
  v_cruise_kph: float = 100.0
  initial_d: float = 0.0
  command_lane_change_left_at_s: float | None = None
  road: RoadConfig = field(default_factory=RoadConfig)
  env: EnvironmentConfig = field(default_factory=EnvironmentConfig)
  mount: MountConfig = field(default_factory=MountConfig)
  actors: list[ActorConfig] = field(default_factory=list)
  criteria: PassCriteria = field(default_factory=PassCriteria)
  tags: list[str] = field(default_factory=list)
  source: str = "procedural"  # procedural | core_suite | openscenario

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> "FullScenarioSpec":
    return cls(
      scenario_id=data["scenario_id"],
      category=data["category"],
      seed=int(data.get("seed", 0)),
      description=data.get("description", ""),
      duration_s=float(data.get("duration_s", 18.0)),
      v_cruise_kph=float(data.get("v_cruise_kph", 100.0)),
      initial_d=float(data.get("initial_d", 0.0)),
      command_lane_change_left_at_s=data.get("command_lane_change_left_at_s"),
      road=RoadConfig(**data.get("road", {})),
      env=EnvironmentConfig(**data.get("env", {})),
      mount=MountConfig(**data.get("mount", {})),
      actors=[ActorConfig(**a) for a in data.get("actors", [])],
      criteria=PassCriteria(**data.get("criteria", {})),
      tags=list(data.get("tags", [])),
      source=data.get("source", "procedural"),
    )


def make_s_curve_road(radius_m: float = 280.0, lead_in_m: float = 80.0,
                      transition_m: float = 60.0, arc_m: float = 240.0,
                      direction: int = 1) -> Road:
  k1 = float(direction) / radius_m
  k2 = -k1
  return Road([
    RoadSegment(lead_in_m, lambda _s: 0.0),
    RoadSegment(transition_m, lambda s, k=k1, L=transition_m: k * (s / L)),
    RoadSegment(arc_m, lambda _s, k=k1: k),
    RoadSegment(transition_m * 1.5, lambda s, k=k1, L=transition_m * 1.5: k * (1.0 - 2.0 * s / L)),
    RoadSegment(arc_m, lambda _s, k=k2: k),
    RoadSegment(transition_m, lambda s, k=k2, L=transition_m: k * (1.0 - s / L)),
    RoadSegment(300.0, lambda _s: 0.0),
  ])


def make_construction_road(length_m: float = 1200.0, s_start: float = 220.0,
                           s_end: float = 520.0, shift_m: float = 0.35) -> Road:
  trans = 60.0
  k_peak = shift_m / (trans * trans * 0.5)
  k_peak = max(-0.0025, min(0.0025, k_peak))
  mid = max(60.0, s_end - s_start - 2 * trans)
  tail = max(200.0, length_m - s_end)
  return Road([
    RoadSegment(max(60.0, s_start), lambda _s: 0.0),
    RoadSegment(trans, lambda s, k=k_peak, L=trans: k * math.sin(math.pi * s / L)),
    RoadSegment(mid, lambda _s: 0.0),
    RoadSegment(trans, lambda s, k=-k_peak, L=trans: k * math.sin(math.pi * s / L)),
    RoadSegment(tail, lambda _s: 0.0),
  ])


def build_road_from_config(cfg: RoadConfig) -> Road:
  rt = cfg.road_type
  if rt in ("straight", "uae_highway"):
    return make_straight_road(max(600.0, cfg.length_m))
  if rt == "curve":
    r = max(60.0, cfg.curve_radius_m)
    arc = max(160.0, r * math.radians(max(20.0, cfg.curve_angle_deg)))
    road = make_curve_road(radius_m=r, lead_in_m=80.0, transition_m=60.0, arc_m=arc)
    if cfg.curve_direction < 0:
      return Road([RoadSegment(seg.length_m, (lambda fn: (lambda s: -fn(s)))(seg.curvature_fn)) for seg in road.segments])
    return road
  if rt == "s_curve":
    return make_s_curve_road(radius_m=max(100.0, cfg.curve_radius_m), direction=cfg.curve_direction)
  if rt == "roundabout":
    return make_roundabout_road(radius_m=max(20.0, cfg.roundabout_radius_m))
  if rt == "construction_zone":
    s0 = cfg.construction_zone_s[0] if len(cfg.construction_zone_s) >= 2 else 200.0
    s1 = cfg.construction_zone_s[1] if len(cfg.construction_zone_s) >= 2 else 520.0
    return make_construction_road(cfg.length_m, s0, s1, cfg.construction_shift_m)
  return make_straight_road(max(600.0, cfg.length_m))


def build_actor_from_config(a: ActorConfig) -> TrafficActor:
  v0 = a.v0_kph * KPH_TO_MS
  vt = a.target_v_kph * KPH_TO_MS
  d0 = a.d0
  dtgt = a.target_d
  t0 = a.trigger_t
  dur = max(0.5, a.maneuver_duration_s)
  decel = max(0.5, abs(a.decel_mps2))

  d_fn = None
  v_fn = None

  if a.behavior == "pass_away":
    v_fn = lambda t, _s, v0=v0, vt=vt, t0=t0: v0 if t < t0 else vt
  elif a.behavior == "cut_in":
    d_fn = lambda t, _s, d0=d0, dtgt=dtgt, t0=t0, dur=dur: (
      d0 if t < t0 else (dtgt if t > t0 + dur else d0 + (dtgt - d0) * ((t - t0) / dur))
    )
    v_fn = lambda t, _s, v0=v0, vt=vt, t0=t0, decel=decel: (
      v0 if t < t0 + 0.5 else max(vt, v0 - decel * (t - (t0 + 0.5)))
    )
  elif a.behavior == "hard_brake":
    v_fn = lambda t, _s, v0=v0, vt=vt, t0=t0, decel=decel: (
      v0 if t < t0 else max(vt, v0 - decel * (t - t0))
    )
  elif a.behavior == "stop_and_go":
    v_fn = lambda t, _s, v0=v0, t0=t0, dur=dur: (
      v0 if t < t0 else (max(0.0, v0 - 3.0 * (t - t0)) if t < t0 + dur else min(v0, 2.0 * (t - t0 - dur)))
    )
  elif a.behavior == "stalled":
    v0 = 0.0
    v_fn = lambda _t, _s: 0.0
  elif a.behavior == "cross_pedestrian":
    v0 = 0.0
    v_fn = lambda _t, _s: 0.0
    d_fn = lambda t, _s, d0=d0, dtgt=dtgt, t0=t0, dur=dur: (
      d0 if t < t0 else (dtgt if t > t0 + dur else d0 + (dtgt - d0) * ((t - t0) / dur))
    )
  elif a.behavior == "drift_close":
    d_fn = lambda t, _s, d0=d0, dtgt=dtgt, t0=t0, dur=dur: (
      d0 if t < t0 else (dtgt if t > t0 + dur else d0 + (dtgt - d0) * ((t - t0) / dur))
    )

  return TrafficActor(
    actor_id=a.actor_id,
    s=a.s0,
    d=d0,
    v=v0,
    length_m=a.length_m,
    width_m=a.width_m,
    d_fn=d_fn,
    v_fn=v_fn,
    kind=a.kind,
  )


def _gen_category_scenario(cat: str, idx: int, rng: random.Random) -> FullScenarioSpec:
  sid = f"{cat}_{idx:04d}"
  seed = rng.randint(1, 2**31 - 1)

  if cat == "uae_highway_multilane":
    lanes = rng.choice([5, 6])
    v_kph = rng.choice([100.0, 110.0, 120.0, 130.0, 140.0])
    lw = rng.uniform(3.55, 3.85)
    gantries = [round(rng.uniform(180, 350), 1), round(rng.uniform(550, 850), 1)]
    r_type = rng.choice(["uae_highway", "uae_highway", "curve"])
    radius = rng.uniform(450.0, 1200.0) if r_type == "curve" else 0.0
    actors: list[ActorConfig] = []
    if rng.random() < 0.65:
      side = rng.choice([-1, 1])
      actors.append(ActorConfig(
        actor_id="hw_adj",
        kind=rng.choice(["car", "suv", "truck"]),
        s0=rng.uniform(-4.0, 10.0),
        d0=side * rng.uniform(lw - 0.55, lw - 0.15),
        v0_kph=v_kph,
        behavior="pass_away",
        trigger_t=rng.uniform(8.0, 12.0),
        target_v_kph=v_kph + 20.0,
      ))
    return FullScenarioSpec(
      scenario_id=sid, category=cat, seed=seed,
      description=f"UAE {lanes}-lane highway at {v_kph:.0f} km/h with Salik gantries",
      duration_s=16.0, v_cruise_kph=v_kph, initial_d=rng.uniform(-0.18, 0.18),
      road=RoadConfig(road_type=r_type, num_lanes=lanes, lane_width_m=lw, length_m=1800.0,
                      curve_radius_m=radius, curve_direction=rng.choice([-1, 1]),
                      gantry_positions_m=gantries, speed_limit_kph=v_kph),
      env=EnvironmentConfig(weather=rng.choice(["clear", "clear", "sand_haze", "sunset_glare"]),
                            visibility_m=rng.uniform(400.0, 1000.0),
                            sun_glare_intensity=rng.uniform(0.0, 0.45)),
      actors=actors,
      criteria=PassCriteria(max_lat_dev_pass_m=0.45, min_gap_pass_m=0.85 if actors else None),
      tags=["uae", "highway", f"{lanes}lane"],
    )

  if cat == "curved_roads_and_ramps":
    is_s = rng.random() < 0.4
    v_kph = rng.uniform(50.0, 115.0)
    min_r = max(85.0, ((v_kph * KPH_TO_MS) ** 2) / 2.2)
    radius = rng.uniform(min_r, min_r * 2.4)
    return FullScenarioSpec(
      scenario_id=sid, category=cat, seed=seed,
      description=f"{'S-curve' if is_s else 'Curve'} R={radius:.0f} m at {v_kph:.0f} km/h",
      duration_s=18.0, v_cruise_kph=v_kph, initial_d=rng.uniform(-0.12, 0.12),
      road=RoadConfig(road_type="s_curve" if is_s else "curve", num_lanes=rng.choice([2, 3, 4]),
                      curve_radius_m=radius, curve_direction=rng.choice([-1, 1]),
                      curve_angle_deg=rng.uniform(30.0, 90.0), speed_limit_kph=v_kph),
      criteria=PassCriteria(max_lat_dev_pass_m=0.48),
      tags=["curve", "s_curve" if is_s else "ramp"],
    )

  if cat == "roundabouts":
    radius = rng.uniform(24.0, 46.0)
    v_kph = min(40.0, max(24.0, math.sqrt(radius * 1.9) * 3.6))
    return FullScenarioSpec(
      scenario_id=sid, category=cat, seed=seed,
      description=f"UAE multi-lane roundabout R={radius:.0f} m at {v_kph:.0f} km/h",
      duration_s=18.0, v_cruise_kph=v_kph,
      road=RoadConfig(road_type="roundabout", num_lanes=rng.choice([2, 3]),
                      roundabout_radius_m=radius, speed_limit_kph=40.0),
      criteria=PassCriteria(max_lat_dev_pass_m=0.55),
      tags=["uae", "roundabout"],
    )

  if cat == "adjacent_crowding":
    v_kph = rng.uniform(65.0, 130.0)
    mode = rng.choice(["left", "right", "both", "truck_left", "truck_right"])
    lw = rng.uniform(3.5, 3.75)
    encroach = rng.uniform(0.25, 0.55)
    actors = []
    if mode in ("left", "both", "truck_left"):
      is_truck = mode == "truck_left"
      actors.append(ActorConfig(
        actor_id="adj_left", kind="truck" if is_truck else "car",
        s0=rng.uniform(-2.0, 2.0), d0=lw - encroach, v0_kph=v_kph,
        length_m=11.0 if is_truck else 4.6, width_m=2.45 if is_truck else 1.90,
        behavior="pass_away" if mode != "both" else "constant",
        trigger_t=10.0, target_v_kph=v_kph + 22.0,
      ))
    if mode in ("right", "both", "truck_right"):
      is_truck = mode == "truck_right"
      actors.append(ActorConfig(
        actor_id="adj_right", kind="truck" if is_truck else "car",
        s0=rng.uniform(-2.0, 2.0), d0=-(lw - encroach), v0_kph=v_kph,
        length_m=11.0 if is_truck else 4.6, width_m=2.45 if is_truck else 1.90,
        behavior="pass_away" if mode != "both" else "constant",
        trigger_t=10.0, target_v_kph=v_kph + 22.0,
      ))
    return FullScenarioSpec(
      scenario_id=sid, category=cat, seed=seed,
      description=f"Adjacent crowding ({mode}, encroach={encroach:.2f} m) at {v_kph:.0f} km/h",
      duration_s=18.0, v_cruise_kph=v_kph,
      road=RoadConfig(road_type="uae_highway", num_lanes=4, lane_width_m=lw, length_m=1600.0, speed_limit_kph=v_kph),
      actors=actors,
      criteria=PassCriteria(max_lat_dev_pass_m=0.45 if mode != "both" else 0.25, min_gap_pass_m=0.75),
      tags=["lateral_buffer", mode],
    )

  if cat == "aggressive_cut_ins":
    v_kph = rng.uniform(70.0, 125.0)
    side = rng.choice([-1, 1])
    s0 = rng.uniform(22.0, 38.0)
    decel = rng.uniform(2.0, 4.2)
    target_v = max(45.0, v_kph - rng.uniform(18.0, 38.0))
    return FullScenarioSpec(
      scenario_id=sid, category=cat, seed=seed,
      description=f"Cut-in from {'left' if side > 0 else 'right'} at {s0:.0f} m ahead, braking to {target_v:.0f} km/h",
      duration_s=18.0, v_cruise_kph=v_kph,
      road=RoadConfig(road_type="uae_highway", num_lanes=4, length_m=1500.0, speed_limit_kph=v_kph),
      actors=[ActorConfig(
        actor_id="cutter", kind=rng.choice(["car", "suv"]),
        s0=s0, d0=side * DEFAULT_LANE_WIDTH_M, v0_kph=max(55.0, v_kph - 6.0),
        behavior="cut_in", trigger_t=rng.uniform(3.0, 5.0),
        maneuver_duration_s=rng.uniform(2.0, 3.2), target_d=0.0,
        target_v_kph=target_v, decel_mps2=decel,
      )],
      criteria=PassCriteria(max_lat_dev_pass_m=0.40, min_gap_pass_m=4.0),
      tags=["cut_in", "safety"],
    )

  if cat == "stalled_and_lead_braking":
    sub = rng.choice(["stalled", "hard_brake", "stop_and_go"])
    if sub == "stalled":
      v_kph = rng.uniform(55.0, 95.0)
      s0 = rng.uniform(85.0, 130.0)
      actor = ActorConfig(actor_id="stalled_veh", kind="stalled_car", s0=s0, d0=rng.uniform(-0.25, 0.25),
                          v0_kph=0.0, behavior="stalled")
      desc = f"Stalled vehicle {s0:.0f} m ahead at {v_kph:.0f} km/h"
    elif sub == "hard_brake":
      v_kph = rng.uniform(75.0, 120.0)
      s0 = rng.uniform(34.0, 52.0)
      decel = rng.uniform(2.8, 4.2)
      actor = ActorConfig(actor_id="lead_braker", kind="car", s0=s0, d0=0.0, v0_kph=v_kph,
                          behavior="hard_brake", trigger_t=3.5, target_v_kph=25.0, decel_mps2=decel)
      desc = f"Lead hard braking (-{decel:.1f} m/s^2) from {v_kph:.0f} km/h"
    else:
      v_kph = rng.uniform(45.0, 75.0)
      actor = ActorConfig(actor_id="lead_sng", kind="car", s0=32.0, d0=0.0, v0_kph=v_kph,
                          behavior="stop_and_go", trigger_t=3.0, maneuver_duration_s=5.0)
      desc = f"Stop-and-go traffic from {v_kph:.0f} km/h"
    return FullScenarioSpec(
      scenario_id=sid, category=cat, seed=seed, description=desc,
      duration_s=18.0, v_cruise_kph=v_kph,
      road=RoadConfig(road_type="straight", num_lanes=3, length_m=1500.0, speed_limit_kph=v_kph),
      actors=[actor],
      criteria=PassCriteria(max_lat_dev_pass_m=0.35, min_gap_pass_m=3.5),
      tags=["longitudinal", sub],
    )

  if cat == "pedestrians_and_urban":
    v_kph = rng.uniform(32.0, 55.0)
    s0 = rng.uniform(55.0, 90.0)
    side = rng.choice([-1, 1])
    return FullScenarioSpec(
      scenario_id=sid, category=cat, seed=seed,
      description=f"Urban pedestrian crossing {s0:.0f} m ahead at {v_kph:.0f} km/h",
      duration_s=16.0, v_cruise_kph=v_kph,
      road=RoadConfig(road_type="straight", num_lanes=2, lane_width_m=3.4, length_m=800.0, speed_limit_kph=50.0),
      actors=[ActorConfig(
        actor_id="ped_cross", kind="pedestrian",
        s0=s0, d0=side * 2.6, v0_kph=0.0, length_m=0.8, width_m=0.7,
        behavior="cross_pedestrian", trigger_t=rng.uniform(2.0, 4.0),
        maneuver_duration_s=rng.uniform(3.0, 5.0), target_d=-side * 1.2,
      )],
      criteria=PassCriteria(max_lat_dev_pass_m=0.35, min_gap_pass_m=3.0),
      tags=["pedestrian", "urban"],
    )

  if cat == "construction_zones":
    v_kph = rng.uniform(55.0, 85.0)
    shift = rng.choice([-1, 1]) * rng.uniform(0.25, 0.55)
    lw = rng.uniform(3.25, 3.45)
    return FullScenarioSpec(
      scenario_id=sid, category=cat, seed=seed,
      description=f"Construction zone narrowed lane ({lw:.2f} m, shift={shift:+.2f} m) at {v_kph:.0f} km/h",
      duration_s=18.0, v_cruise_kph=v_kph,
      road=RoadConfig(road_type="construction_zone", num_lanes=3, lane_width_m=lw, length_m=1200.0,
                      construction_zone_s=[160.0, 460.0], construction_shift_m=shift, speed_limit_kph=80.0),
      env=EnvironmentConfig(lane_marking_wear=rng.uniform(0.2, 0.6)),
      criteria=PassCriteria(max_lat_dev_pass_m=0.45),
      tags=["construction", "uae"],
    )

  if cat == "sand_haze_night_glare":
    weather = rng.choice(["sand_haze", "sandstorm", "night", "dawn_glare", "sunset_glare", "desert_fog"])
    vis = rng.uniform(45.0, 180.0) if weather in ("sandstorm", "desert_fog") else rng.uniform(200.0, 500.0)
    glare = rng.uniform(0.6, 0.95) if "glare" in weather else rng.uniform(0.0, 0.2)
    lux = 0.08 if weather == "night" else rng.uniform(0.45, 0.95)
    v_kph = rng.uniform(75.0, 120.0)
    return FullScenarioSpec(
      scenario_id=sid, category=cat, seed=seed,
      description=f"UAE {weather} (vis={vis:.0f} m, glare={glare:.2f}) at {v_kph:.0f} km/h",
      duration_s=16.0, v_cruise_kph=v_kph, initial_d=rng.uniform(-0.15, 0.15),
      road=RoadConfig(road_type=rng.choice(["uae_highway", "curve"]), num_lanes=5,
                      curve_radius_m=rng.uniform(500.0, 900.0), speed_limit_kph=v_kph),
      env=EnvironmentConfig(weather=weather, visibility_m=vis, sun_glare_intensity=glare,
                            lane_marking_wear=rng.uniform(0.15, 0.5), ambient_lux=lux),
      criteria=PassCriteria(max_lat_dev_pass_m=0.45),
      tags=["weather", weather, "uae"],
    )

  if cat == "lane_marking_wear":
    wear = rng.uniform(0.45, 0.92)
    v_kph = rng.uniform(70.0, 115.0)
    return FullScenarioSpec(
      scenario_id=sid, category=cat, seed=seed,
      description=f"Worn/sand-obscured lane markings (wear={wear:.2f}) at {v_kph:.0f} km/h",
      duration_s=16.0, v_cruise_kph=v_kph, initial_d=rng.uniform(-0.15, 0.15),
      road=RoadConfig(road_type=rng.choice(["straight", "curve"]), num_lanes=3,
                      curve_radius_m=rng.uniform(450.0, 800.0), speed_limit_kph=v_kph),
      env=EnvironmentConfig(weather=rng.choice(["clear", "sand_haze"]), lane_marking_wear=wear),
      criteria=PassCriteria(max_lat_dev_pass_m=0.45),
      tags=["lane_wear", "perception"],
    )

  if cat == "mount_tilt_offset_sweep":
    sub = rng.choice(["in_range_tilt", "extreme_tilt", "lateral_offset", "combined_mount"])
    if sub == "in_range_tilt":
      pitch = rng.uniform(-7.0, 11.0)
      yaw = rng.uniform(-3.5, 3.5)
      lat_off = 0.0
    elif sub == "extreme_tilt":
      pitch = rng.choice([rng.uniform(-12.0, -8.5), rng.uniform(13.5, 16.0)])
      yaw = rng.choice([rng.uniform(-6.5, -4.5), rng.uniform(4.5, 6.5)])
      lat_off = 0.0
    elif sub == "lateral_offset":
      pitch = rng.uniform(-2.0, 2.0)
      yaw = rng.uniform(-1.5, 1.5)
      lat_off = rng.choice([-1, 1]) * rng.uniform(0.12, 0.32)
    else:
      pitch = rng.uniform(-6.0, 10.0)
      yaw = rng.uniform(-3.5, 3.5)
      lat_off = rng.choice([-1, 1]) * rng.uniform(0.10, 0.28)
    roll = rng.uniform(-3.0, 3.0)
    v_kph = rng.uniform(80.0, 120.0)
    return FullScenarioSpec(
      scenario_id=sid, category=cat, seed=seed,
      description=f"Mount sweep ({sub}: pitch={pitch:+.1f}d, yaw={yaw:+.1f}d, lat={lat_off:+.2f}m) at {v_kph:.0f} km/h",
      duration_s=18.0, v_cruise_kph=v_kph,
      road=RoadConfig(road_type="straight", num_lanes=3, length_m=1500.0, speed_limit_kph=v_kph),
      mount=MountConfig(pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll, lateral_offset_m=lat_off),
      criteria=PassCriteria(max_lat_dev_pass_m=0.22 if sub == "lateral_offset" else 0.40),
      tags=["mount", sub],
    )

  # compound_edge_cases
  v_kph = rng.uniform(85.0, 125.0)
  weather = rng.choice(["sand_haze", "night", "sunset_glare"])
  side = rng.choice([-1, 1])
  lat_off = rng.choice([-1, 1]) * rng.uniform(0.12, 0.25)
  return FullScenarioSpec(
    scenario_id=sid, category=cat, seed=seed,
    description=f"Compound UAE edge case: 5-lane curve + {weather} + adjacent truck + mount offset {lat_off:+.2f} m",
    duration_s=18.0, v_cruise_kph=v_kph, initial_d=rng.uniform(-0.15, 0.15),
    road=RoadConfig(road_type="curve", num_lanes=5, curve_radius_m=rng.uniform(420.0, 750.0),
                    curve_direction=rng.choice([-1, 1]), gantry_positions_m=[300.0], speed_limit_kph=v_kph),
    env=EnvironmentConfig(weather=weather, visibility_m=rng.uniform(140.0, 350.0),
                          sun_glare_intensity=0.7 if "glare" in weather else 0.1,
                          lane_marking_wear=rng.uniform(0.25, 0.65),
                          ambient_lux=0.1 if weather == "night" else 0.7),
    mount=MountConfig(pitch_deg=rng.uniform(-4.0, 7.0), yaw_deg=rng.uniform(-2.5, 2.5), lateral_offset_m=lat_off),
    actors=[ActorConfig(
      actor_id="compound_truck", kind="truck",
      s0=rng.uniform(-2.0, 4.0), d0=side * (DEFAULT_LANE_WIDTH_M - rng.uniform(0.30, 0.48)),
      v0_kph=v_kph, length_m=10.5, width_m=2.40,
      behavior="pass_away", trigger_t=10.0, target_v_kph=v_kph + 18.0,
    )],
    criteria=PassCriteria(max_lat_dev_pass_m=0.50, min_gap_pass_m=0.70),
    tags=["compound", "uae", weather, "lateral_buffer", "mount"],
  )


def generate_scenarios(count: int = 1000, seed: int = 42,
                       categories: list[str] | None = None) -> list[FullScenarioSpec]:
  """Generate count deterministic, stratified scenarios across all requested categories."""
  cats = tuple(categories) if categories else CATEGORIES
  for c in cats:
    if c not in CATEGORIES:
      raise ValueError(f"Unknown category '{c}'. Valid: {', '.join(CATEGORIES)}")
  rng = random.Random(seed)
  specs: list[FullScenarioSpec] = []
  per_cat_idx: dict[str, int] = {c: 0 for c in cats}
  for i in range(count):
    cat = cats[i % len(cats)]
    per_cat_idx[cat] += 1
    specs.append(_gen_category_scenario(cat, per_cat_idx[cat], rng))
  return specs


def to_metadrive_config(spec: FullScenarioSpec) -> dict[str, Any]:
  """Convert a FullScenarioSpec into a MetaDrive PG_MAP_FILE + traffic + mount dictionary."""
  rc = spec.road
  blocks: list[Any] = [None]
  if rc.road_type in ("straight", "uae_highway", "construction_zone"):
    seg_len = max(120.0, rc.length_m / 4.0)
    for _ in range(4):
      blocks.append({"id": "S", "pre_block_socket_index": 0, "length": seg_len})
  elif rc.road_type == "curve":
    r = max(60.0, rc.curve_radius_m)
    blocks.append({"id": "S", "pre_block_socket_index": 0, "length": 100.0})
    blocks.append({"id": "C", "pre_block_socket_index": 0, "length": r, "radius": r,
                   "angle": rc.curve_angle_deg, "dir": 0 if rc.curve_direction > 0 else 1})
    blocks.append({"id": "S", "pre_block_socket_index": 0, "length": 200.0})
  elif rc.road_type == "s_curve":
    r = max(80.0, rc.curve_radius_m)
    d0 = 0 if rc.curve_direction > 0 else 1
    blocks.append({"id": "S", "pre_block_socket_index": 0, "length": 80.0})
    blocks.append({"id": "C", "pre_block_socket_index": 0, "length": r, "radius": r, "angle": 45, "dir": d0})
    blocks.append({"id": "C", "pre_block_socket_index": 0, "length": r, "radius": r, "angle": 45, "dir": 1 - d0})
    blocks.append({"id": "S", "pre_block_socket_index": 0, "length": 150.0})
  elif rc.road_type == "roundabout":
    blocks.append({"id": "S", "pre_block_socket_index": 0, "length": 80.0})
    # MetaDrive pg_space uses inner_radius / exit_radius, and roundabout angle is fixed at 60 deg.
    blocks.append({"id": "O", "pre_block_socket_index": 0,
                   "inner_radius": float(min(45.0, max(15.0, rc.roundabout_radius_m - 8.0))),
                   "exit_radius": 10.0, "angle": 60})
    blocks.append({"id": "S", "pre_block_socket_index": 0, "length": 120.0})

  return {
    "scenario_id": spec.scenario_id,
    "map_config": {
      "type": "block_sequence",
      "lane_num": max(2, min(6, rc.num_lanes)),
      "lane_width": rc.lane_width_m,
      "config": blocks,
    },
    "traffic_density": 0.15 if spec.actors else 0.0,
    "mount": asdict(spec.mount),
    "env": asdict(spec.env),
    "v_cruise_kph": spec.v_cruise_kph,
    "duration_s": spec.duration_s,
    "actors": [asdict(a) for a in spec.actors],
  }


def to_carla_config(spec: FullScenarioSpec) -> dict[str, Any]:
  """Convert a FullScenarioSpec into a CARLA 0.9.15+ town/weather/actor dictionary."""
  town_map = {
    "uae_highway": "Town04",
    "straight": "Town04",
    "curve": "Town04",
    "s_curve": "Town06",
    "roundabout": "Town03",
    "construction_zone": "Town05",
  }
  w = spec.env.weather
  weather_params = {
    "clear": {"sun_altitude_angle": 65.0, "fog_density": 0.0, "cloudiness": 5.0},
    "sand_haze": {"sun_altitude_angle": 45.0, "fog_density": 35.0, "fog_distance": 120.0, "cloudiness": 25.0},
    "sandstorm": {"sun_altitude_angle": 30.0, "fog_density": 75.0, "fog_distance": 45.0, "cloudiness": 70.0},
    "night": {"sun_altitude_angle": -35.0, "fog_density": 5.0, "cloudiness": 10.0},
    "dawn_glare": {"sun_altitude_angle": 6.0, "fog_density": 15.0, "cloudiness": 10.0},
    "sunset_glare": {"sun_altitude_angle": 5.0, "fog_density": 18.0, "cloudiness": 15.0},
    "desert_fog": {"sun_altitude_angle": 20.0, "fog_density": 65.0, "fog_distance": 60.0, "cloudiness": 40.0},
  }.get(w, {"sun_altitude_angle": 65.0, "fog_density": 0.0})

  return {
    "scenario_id": spec.scenario_id,
    "town": town_map.get(spec.road.road_type, "Town04"),
    "weather": weather_params,
    "mount": asdict(spec.mount),
    "v_cruise_kph": spec.v_cruise_kph,
    "duration_s": spec.duration_s,
    "actors": [asdict(a) for a in spec.actors],
    "construction_cones": bool(spec.road.construction_zone_s),
  }


def save_scenarios_jsonl(specs: list[FullScenarioSpec], path: str) -> None:
  with open(path, "w") as f:
    for s in specs:
      f.write(json.dumps(s.to_dict()) + "\n")


def load_scenarios_jsonl(path: str) -> list[FullScenarioSpec]:
  out: list[FullScenarioSpec] = []
  with open(path) as f:
    for line in f:
      line = line.strip()
      if line:
        out.append(FullScenarioSpec.from_dict(json.loads(line)))
  return out
