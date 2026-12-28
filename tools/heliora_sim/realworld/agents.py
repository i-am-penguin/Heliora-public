"""Log-replay and reactive IDM / lane-change traffic for closed-loop scenes."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tools.heliora_sim.physics import TrafficActor
from tools.heliora_sim.realworld.scene import AgentTrack, RealScene


def idm_accel(v: float, v_lead: float, gap: float, v_des: float,
              a_max: float = 1.4, b: float = 2.0, t_head: float = 1.3,
              s0: float = 3.5) -> float:
  v = max(0.0, v)
  gap = max(0.4, gap)
  s_star = s0 + max(0.0, v * t_head + v * (v - v_lead) / (2.0 * math.sqrt(max(a_max * b, 1e-3))))
  a = a_max * (1.0 - (v / max(v_des, 1.0)) ** 4 - (s_star / gap) ** 2)
  return float(max(-4.0, min(a_max, a)))


@dataclass
class SimAgent:
  track: AgentTrack
  reactive: bool
  s: float = 0.0
  d: float = 0.0
  v: float = 0.0
  cut_in: bool = False
  cut_in_t0: float | None = None
  cut_in_from_d: float = 0.0
  prev_d: float | None = None
  yield_delay_s: float = 0.0
  yield_decel: float = 4.0
  seen_close_t: float | None = None

  def as_actor(self) -> TrafficActor:
    return TrafficActor(
      actor_id=self.track.agent_id,
      s=self.s,
      d=self.d,
      v=self.v,
      length_m=self.track.length_m,
      width_m=self.track.width_m,
      kind=self.track.kind,
    )


def spawn_agents(scene: RealScene, reactive: bool, cut_in: bool = False) -> list[SimAgent]:
  agents: list[SimAgent] = []
  for i, tr in enumerate(scene.agents):
    x, y, _yaw, v = tr.sample(float(scene.ego_t[0]) if len(scene.ego_t) else 0.0)
    s, d, _h = scene.project(x, y)
    use_reactive = reactive if getattr(tr, "reactive_override", None) is None else bool(tr.reactive_override)
    ag = SimAgent(track=tr, reactive=use_reactive, s=s, d=d, v=float(v))
    ag.yield_delay_s = float(getattr(tr, "yield_delay_s", 0.0))
    ag.yield_decel = float(getattr(tr, "yield_decel", 4.0))
    if cut_in and i == 0 and abs(d) > 1.8:
      ag.cut_in = True
      ag.cut_in_t0 = 3.0
      ag.cut_in_from_d = d
    agents.append(ag)
  if cut_in and not any(a.cut_in for a in agents):
    # Inject a close adjacent cut-in using recorded ego speed when the log has no neighbour.
    v0 = float(scene.ego_v[0]) if len(scene.ego_v) else 20.0
    dummy = AgentTrack(
      agent_id="uae_cutin",
      t=np.array([0.0, scene.duration_s]),
      x=np.array([0.0, 0.0]),
      y=np.array([0.0, 0.0]),
      yaw=np.array([0.0, 0.0]),
      v=np.array([v0, v0]),
      kind="car",
    )
    agents.append(SimAgent(
      track=dummy, reactive=True, s=18.0, d=scene.lane_width_m, v=v0 + 1.5,
      cut_in=True, cut_in_t0=2.5, cut_in_from_d=scene.lane_width_m,
    ))
  return agents


def step_agents(agents: list[SimAgent], scene: RealScene, t: float, dt: float,
                ego_s: float, ego_d: float, ego_v: float) -> list[TrafficActor]:
  actors: list[TrafficActor] = []
  # Sort by s so IDM can find the lead.
  order = sorted(range(len(agents)), key=lambda i: agents[i].s)
  lead_of: dict[int, SimAgent | None] = {i: None for i in range(len(agents))}
  for idx, i in enumerate(order):
    for j in order[idx + 1:]:
      if abs(agents[j].d - agents[i].d) < 1.7:
        lead_of[i] = agents[j]
        break

  for i, ag in enumerate(agents):
    if ag.reactive:
      v_des = max(ag.v, float(np.interp(t, scene.ego_t, scene.ego_v)) if len(scene.ego_t) else ag.v)
      v_des = max(4.0, v_des)
      lead = lead_of[i]
      # Ego can become the lead if it is ahead in-path.
      gap = 80.0
      v_lead = v_des
      if lead is not None:
        gap = lead.s - ag.s - 0.5 * (lead.track.length_m + ag.track.length_m)
        v_lead = lead.v
      if ego_s > ag.s and abs(ego_d - ag.d) < 1.7:
        gap_ego = ego_s - ag.s - 0.5 * (4.8 + ag.track.length_m)
        if gap_ego < gap:
          gap = gap_ego
          v_lead = ego_v
      a = idm_accel(ag.v, v_lead, gap, v_des)
      ag.v = max(0.0, ag.v + a * dt)
      ag.s += ag.v * dt
      if ag.cut_in and ag.cut_in_t0 is not None and t >= ag.cut_in_t0:
        tau = min(1.0, (t - ag.cut_in_t0) / 2.4)
        poly = 10.0 * tau ** 3 - 15.0 * tau ** 4 + 6.0 * tau ** 5
        ag.d = ag.cut_in_from_d * (1.0 - poly)
      else:
        # Mild lane-keep toward recorded lateral offset.
        x, y, _yaw, _v = ag.track.sample(t)
        _s, d_log, _h = scene.project(x, y)
        if not ag.cut_in:
          ag.d += 0.15 * (d_log - ag.d)
    else:
      x, y, _yaw, v = ag.track.sample(t)
      s, d, _h = scene.project(x, y)
      # Logged followers do not see the closed-loop ego. If ego is ahead in-path
      # and slower, yield with IDM so a Heliora brake is not a rear-end replay.
      # Once a follower has reacted to ego, keep its yielded state. Snapping back
      # to the scripted path drives it through a stopped ego.
      holding = ag.seen_close_t is not None
      if holding or (ego_s > ag.s and abs(ego_d - d) < 1.7 and ego_v + 0.4 < max(ag.v, v)):
        if ag.seen_close_t is None:
          ag.seen_close_t = t
        # A fast tailgater reacts late and cannot brake harder than yield_decel.
        gap_now = ego_s - ag.s - 0.5 * (4.8 + ag.track.length_m)
        closing_now = max(0.0, ag.v - ego_v)
        imminent = gap_now < max(8.0, closing_now * 1.6 + 6.0)
        # Stay on the yielded trajectory for the rest of the encounter.
        gap = ego_s - ag.s - 0.5 * (4.8 + ag.track.length_m)
        a = idm_accel(ag.v if ag.v > 0.1 else v, ego_v, gap, max(v, 4.0))
        a = max(a, -abs(ag.yield_decel))
        need = closing_now * closing_now / max(2.0 * max(gap_now - 4.0, 0.8), 1.0)
        a = min(a, -min(5.5, max(abs(ag.yield_decel), need)))
        # Keep the yielded speed. Falling back to the scripted speed when the
        # follower nearly stops relaunches it into the stopped ego.
        ag.v = max(0.0, ag.v + a * dt)
        ag.s = ag.s + ag.v * dt
        ag.d = d
      else:
        ag.s, ag.d, ag.v = s, d, float(v)
    actor = ag.as_actor()
    if getattr(ag.track, "reveal_s", None) is not None:
      actor.reveal_s = float(ag.track.reveal_s)
    actor.prev_d = ag.prev_d if ag.prev_d is not None else ag.d
    ag.prev_d = ag.d
    actors.append(actor)
  return actors
