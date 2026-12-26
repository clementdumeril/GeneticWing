"""Phase 4: plans flown in the real air and replanned from the state reached.

In phase 3 every planner is scored in the air it planned in. Here the two part:

* the **air** is the S1 situation (strip wing included) plus, optionally, Dryden
  turbulence (:class:`~geneticwing.wind.turbulence.DrydenTurbulence`);
* the planner only has a **belief**: the thermal's centre and strength and the
  wind, each off by a sampled error (:func:`sample_belief`).

Every ``replan_every`` seconds (open loop: never) the planner plans the next
60 s in its belief, from the state the aircraft has reached; the path tracker
of :mod:`geneticwing.simulation` flies that plan in the real air (attitude lag,
bank-rate limit, motor), its attitude carried over from one segment to the
next. The whole flight is then scored like a plan, in the real air under the
nominal constraints, and :func:`stall_flags` says whether it actually stalled
(beyond the margins the scores use). A 6-DOF flight's C_L margin, bank and
stall are read on the airframe itself (:func:`airframe_envelope`).

Replanning only helps if it costs nothing when the belief is right, so every
plan aims at the energy at the end of the flight (a shrinking horizon: a plan
scored 60 s ahead puts its gain at the end of its window, and replanning every
10 s would push that gain away for ever), starts from the state reached
(velocity, acceleration, attitude; the command-VAE planners leave out the climb
or dive angle, see :class:`_CommandPlanner`), keeps the orbit direction already
taken, is warm-started from the rest of the previous plan, and has that rest as
a candidate: in its belief a new plan is never worse than carrying on.

Planners share one call signature (:class:`Planner`): they take a belief
scenario and the :class:`Start` and return a :class:`Plan` in the world frame.
:class:`TeacherPlanner` is the dataset teacher (law seeds, then the NLP with
margins), :class:`LatentPlanner` the GA over the command VAE,
:class:`PriorPlanner` the best of a few prior samples (no search) and
:class:`DistilledPlanner` the best of a few samples of the generator distilled
from the GA.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from geneticwing.benchmarks import (
    MOTOR_THRUST,
    SBXC,
    WEATHER_CONTEXT_DIM,
    canonical_scenario,
    heading_frame_context,
    platform_for,
    with_margins,
)
from geneticwing.flatness import FlatState, flat_state
from geneticwing.planning.local import solve_local
from geneticwing.policies import law_seeds, seed_theta, simulate_law
from geneticwing.seeding import fit_genome
from geneticwing.simulation import TrackerConfig, simulate_tracking
from geneticwing.soaring import Evaluation, LoiterMission, SoaringProblem, SoaringScenario
from geneticwing.strip import protected_cl, turn_loads
from geneticwing.wind.base import UniformWind, WindField
from geneticwing.wind.thermal import Thermal
from geneticwing.wind.turbulence import DrydenTurbulence

if TYPE_CHECKING:
    from geneticwing.gzplant import GazeboPlant
    from geneticwing.latent import ConditionalVAE
    from geneticwing.sixdof import SixDofPlant
    from geneticwing.student import FlowMatchingStudent
    from geneticwing.torchsim import SimConfig


# -- belief ------------------------------------------------------------------------------
@dataclass(frozen=True)
class Belief:
    """What the planner thinks the air is: the thermal (core at t = 0, world frame) and the wind."""

    center: tuple[float, float]  # m
    w_star: float  # m/s
    wind: tuple[float, float]  # m/s, horizontal; the thermal is believed to drift with it


def _air_parts(situation: SoaringScenario) -> tuple[Thermal, np.ndarray]:
    """The situation's thermal and its horizontal wind ``(2,)``, m/s."""
    parts = situation.wind.components
    thermal = next(p for p in parts if isinstance(p, Thermal))
    wind = next(p for p in parts if isinstance(p, UniformWind)).velocity
    return thermal, np.asarray(wind[:2], dtype=float)


def exact_belief(situation: SoaringScenario) -> Belief:
    """The belief without error: the situation's own thermal and wind."""
    thermal, wind = _air_parts(situation)
    return Belief(tuple(thermal.center), float(thermal.w_star), tuple(wind))


def sample_belief(
    situation: SoaringScenario,
    rng: np.random.Generator,
    center_sigma: float = 0.0,
    w_star_sigma: float = 0.0,
    wind_sigma: float = 0.0,
) -> Belief:
    """Belief off by Gaussian errors: centre (m per axis), log of w* and wind (m/s per axis)."""
    thermal, wind = _air_parts(situation)
    center = np.asarray(thermal.center) + center_sigma * rng.standard_normal(2)
    w_star = thermal.w_star * np.exp(w_star_sigma * rng.standard_normal())
    wind = wind + wind_sigma * rng.standard_normal(2)
    return Belief(tuple(center), float(w_star), tuple(wind))


def belief_scenario(
    situation: SoaringScenario,
    belief: Belief,
    t0: float,
    position: np.ndarray,
    velocity: np.ndarray,
    acceleration: np.ndarray | None = None,
    horizon: float | None = None,
) -> SoaringScenario:
    """The planning problem at time ``t0``: the situation as believed, starting from the state reached.

    ``position``, ``velocity`` (ground-relative) and ``acceleration`` are in the
    world frame (ENU, m and s); the scenario's clock starts at ``t0``.
    The believed thermal has drifted with the believed wind since t = 0. The
    initial airspeed and heading are the current ones through the believed air;
    with ``acceleration`` (in flight) the plan also starts from the current
    velocity and acceleration. ``horizon`` is the time left (the flight's end).
    """
    thermal, _ = _air_parts(situation)
    wind = np.array([belief.wind[0], belief.wind[1], 0.0])
    center = np.asarray(belief.center) + wind[:2] * t0
    air = UniformWind(tuple(wind)) + replace(thermal, center=tuple(center), w_star=belief.w_star, drift=tuple(wind[:2]))
    v_air = np.asarray(velocity, dtype=float) - air(np.asarray(position, dtype=float), 0.0)
    in_flight = acceleration is not None
    mission = situation.mission
    if isinstance(mission, LoiterMission) and any(mission.drift):  # a circle that follows the thermal: the believed one
        mission = replace(mission, center=tuple(float(x) for x in center), drift=tuple(float(x) for x in wind[:2]))
    return replace(
        situation,
        wind=air,
        mission=mission,
        start=tuple(float(x) for x in position),
        heading_deg=float(np.degrees(np.arctan2(v_air[0], v_air[1])) % 360.0),
        airspeed=float(np.linalg.norm(v_air)),
        initial_velocity=tuple(float(x) for x in velocity) if in_flight else None,
        initial_acceleration=tuple(float(x) for x in acceleration) if in_flight else None,
        horizon=situation.horizon if horizon is None else float(horizon),
    )


@dataclass(frozen=True)
class Shifted(WindField):
    """``base`` seen from a clock started at ``t0``."""

    base: WindField
    t0: float  # s

    def __call__(self, position: np.ndarray, t: np.ndarray | float = 0.0) -> np.ndarray:
        return self.base(position, np.asarray(t, dtype=float) + self.t0)


def turbulent_air(situation: SoaringScenario, w20: float, duration: float, seed: int) -> WindField:
    """The situation's wind plus Dryden turbulence of intensity ``w20`` (0: none).

    ``w20`` is the mean wind 20 ft above the ground (m/s), ``duration`` the
    flight's (s). The gusts' longitudinal axis is along the situation's wind,
    their scales those of its start altitude and airspeed.
    """
    if w20 <= 0.0:
        return situation.wind
    _, wind = _air_parts(situation)
    gusts = DrydenTurbulence(
        duration=duration + 10.0,
        airspeed=situation.airspeed,
        altitude=situation.start[2],
        w20=w20,
        heading_deg=float(np.degrees(np.arctan2(wind[0], wind[1]))) if np.any(wind) else 0.0,
        seed=seed,
    )
    return situation.wind + gusts


# -- planners ------------------------------------------------------------------------------
def _select(state: FlatState, k: int) -> FlatState:
    """Trajectory ``k`` of a batch, without the batch axis."""
    return FlatState(**{f.name: getattr(state, f.name)[k] for f in fields(state)})


@dataclass
class Plan:
    """What a planner returns: the trajectory to track, and what it is worth in the air the planner believed in."""

    reference: FlatState  # world frame, clock starting at the planning time
    predicted_cost: float  # in the belief
    predicted_feasible: bool
    commands: np.ndarray | None = None  # unit-box commands (knots * 3) of the command planners


@dataclass(frozen=True)
class Start:
    """What a plan made in flight starts from, besides the position, velocity and acceleration."""

    cl: float
    bank: float  # rad, positive right wing down (clockwise turn)
    thrust: float  # N
    previous: Plan | None = None  # the plan being flown
    elapsed: float = 0.0  # s flown since it was made


class Planner(Protocol):
    """The call every planner of the closed loop answers.

    ``scenario`` is the situation as believed now (:func:`belief_scenario`), its
    horizon the time left; ``rng`` feeds the planners that sample; ``start`` is
    the state reached in flight, None before the first plan of a flight that
    starts level. The plan comes back in the world frame, its clock starting at
    the call.
    """

    def __call__(self, scenario: SoaringScenario, rng: np.random.Generator, start: Start | None = None) -> Plan: ...


def state_features(scenario: SoaringScenario, start: Start | None) -> np.ndarray:
    """What an in-flight generator knows of the aircraft besides the situation: bank, airspeed and C_L, scaled.

    Before the first plan the aircraft flies level at the scenario's airspeed
    (the phase 3 situations); in flight, the state the previous segment ended in.
    """
    ac = scenario.aircraft
    if start is None:
        bank, cl = 0.0, ac.weight / (ac.dynamic_pressure(scenario.airspeed) * ac.wing_area)
    else:
        bank, cl = start.bank, start.cl
    return np.array([bank / 0.6, (scenario.airspeed - 9.0) / 2.0, (cl - 0.8) / 0.3])


def _directions(start: Start | None, threshold_deg: float = 10.0) -> tuple[bool, ...]:
    """Orbit directions to plan in (True = counter-clockwise): the current one once a turn is taken."""
    if start is None or start.previous is None or abs(start.bank) < np.radians(threshold_deg):
        return (True, False)
    return (bool(start.bank < 0.0),)


def _remainder(plan: Plan, elapsed: float, horizon: float) -> tuple[np.ndarray, np.ndarray]:
    """Times and positions of the rest of ``plan`` after ``elapsed``, carried on straight up to ``horizon``."""
    ref = plan.reference
    keep = ref.t > elapsed
    here = np.array([np.interp(elapsed, ref.t, ref.position[:, i]) for i in range(3)])
    t, p = np.concatenate([[0.0], ref.t[keep] - elapsed]), np.vstack([here, ref.position[keep]])
    extra = np.linspace(t[-1], horizon, 6)[1:]
    return np.concatenate([t, extra]), np.vstack([p, p[-1] + (extra - t[-1])[:, None] * ref.velocity[-1]])


class TeacherPlanner:
    """The dataset's teacher: each law seed fitted and refined by the NLP with margins.

    In flight the orbit direction already taken is kept, and the rest of the
    plan being flown is one more NLP start.
    """

    def __init__(self, theta: np.ndarray, nlp_budget: int = 6_000) -> None:
        self.theta, self.nlp_budget = np.asarray(theta), nlp_budget

    def __call__(self, scenario: SoaringScenario, rng: np.random.Generator, start: Start | None = None) -> Plan:
        robust = SoaringProblem(with_margins(scenario))
        genomes = []
        for ccw in _directions(start):
            for overrides in law_seeds(scenario.strip_wing is not None):
                law = simulate_law(robust, seed_theta(self.theta, ccw, overrides)[None])
                genomes.append(fit_genome(robust, law.state.t[0], law.state.position[0]))
        if start is not None and start.previous is not None:
            genomes.append(fit_genome(robust, *_remainder(start.previous, start.elapsed, scenario.horizon)))
        best = None
        for genome in genomes:
            refined, _ = solve_local(robust, genome, self.nlp_budget)
            if best is None or refined.f < best.f:  # Deb ranking: feasible first, then cost
                best = refined
        ev = SoaringProblem(scenario).evaluate(best.x[None], keep_state=True)
        return Plan(_select(ev.state, 0), float(ev.cost[0]), bool(ev.feasible[0]))


class _FirstKnot:
    """A command VAE whose decoded plans start from the current commands (first knot overridden)."""

    def __init__(self, vae: ConditionalVAE, first: np.ndarray) -> None:
        self.vae, self.first, self.latent_dim = vae, first, vae.latent_dim

    def decode(self, z: np.ndarray, context: np.ndarray) -> np.ndarray:
        u = np.array(self.vae.decode(z, context))
        u[..., :3] = self.first
        return u


class _CommandPlanner:
    """Shared by the command-VAE planners: canonical frame in, world frame out, warm start in flight.

    With ``cl_margin`` the plans are searched and scored with that C_L margin
    (fraction of C_L max, for the mean and for every strip-wing section)
    instead of the scenario's: room for tracking errors and gusts. The
    teacher's full margins (``with_margins``) leave no feasible circling in a
    motorless strip-wing climb, so only the stall margin is tightened.

    Known limitation: a plan made in flight is simulated from level flight. The
    simulator (:func:`geneticwing.torchsim.simulate_flights`) starts at the
    current position, heading and airspeed (and, when replanning, commands),
    but with a horizontal air velocity: the climb or dive angle already reached
    is ignored, for the rest of the previous plan too. :class:`TeacherPlanner`
    starts from the actual velocity and acceleration.
    """

    cl_margin: float | None = None

    def __init__(self, vae: ConditionalVAE | None, cfg: SimConfig) -> None:
        self.vae, self.cfg = vae, cfg

    use_z_i: bool = False  # plan with the situation's thermal depth (else the family's 1000 m, as trained)

    @property
    def weather(self) -> bool:
        """Trained on the weather family: 7-term context with z_i, Allen's thermal profile and sink."""
        return getattr(self.vae, "context_dim", 6) == WEATHER_CONTEXT_DIM

    def _problem(self, scenario: SoaringScenario) -> tuple[np.ndarray, SimConfig, SoaringProblem]:
        """The situation's heading-frame context, the simulator's settings and the problem in the canonical frame."""
        if self.cfg.aircraft != scenario.aircraft:
            raise ValueError(
                f"the command VAE was trained for {self.cfg.aircraft.name!r}, the situation flies "
                f"{scenario.aircraft.name!r}"
            )
        platform = platform_for(scenario.aircraft, default=SBXC)
        if self.weather:  # the situation's thermal is taken with Allen's profile, at its own z_i
            context = heading_frame_context(scenario, weather=True)
            cfg = replace(self.cfg, initial_airspeed=scenario.airspeed)
            canonical = canonical_scenario(
                context, platform, airspeed=scenario.airspeed, strip_wing=scenario.strip_wing, horizon=scenario.horizon
            )
            if self.cl_margin is not None:
                canonical = replace(canonical, cl_margin=self.cl_margin)
            return context, cfg, SoaringProblem(canonical)
        context = heading_frame_context(scenario)
        cfg = replace(self.cfg, initial_airspeed=scenario.airspeed)
        canonical = canonical_scenario(
            context, platform, airspeed=scenario.airspeed, strip_wing=scenario.strip_wing, horizon=scenario.horizon
        )
        if self.use_z_i:
            from geneticwing.torchsim import canonical_wind

            z_i = next(c for c in scenario.wind.components if isinstance(c, Thermal)).z_i
            cfg = replace(cfg, z_i=float(z_i))
            canonical = replace(canonical, wind=canonical_wind(context, z_i))
        if self.cl_margin is not None:
            canonical = replace(canonical, cl_margin=self.cl_margin)
        return context, cfg, SoaringProblem(canonical)

    def _in_flight(
        self, start: Start | None, context: np.ndarray, cfg: SimConfig
    ) -> tuple[ConditionalVAE | _FirstKnot, np.ndarray | None, np.ndarray | None]:
        """Decoder to use, the rest of the previous plan's commands (a candidate), and its latent code."""
        from geneticwing.physvae import to_unit_commands

        if start is None or start.previous is None or start.previous.commands is None:
            return self.vae, None, None
        first = to_unit_commands(np.array([[[start.cl, start.bank, start.thrust]]]), cfg)[0]
        knots = start.previous.commands.reshape(cfg.knots, 3)
        shift = min(int(round(start.elapsed / (cfg.horizon / (cfg.knots - 1)))), cfg.knots - 1)
        rest = np.vstack([knots[shift:], np.repeat(knots[-1:], shift, axis=0)]).ravel()
        rest[:3] = first
        return _FirstKnot(self.vae, first), rest[None], self.vae.encode(rest[None], context[None])

    def _to_world(self, ev: Evaluation, k: int, scenario: SoaringScenario, commands: np.ndarray) -> Plan:
        """Flight ``k`` of ``ev``, turned from the canonical frame (start at the origin, nose along +x) to the world."""
        s = _select(ev.state, k)
        h = np.radians(scenario.heading_deg)
        rot = np.array([[np.sin(h), -np.cos(h), 0.0], [np.cos(h), np.sin(h), 0.0], [0.0, 0.0, 1.0]])
        offset = np.array([scenario.start[0], scenario.start[1], 0.0])
        p, v, a = s.position @ rot.T + offset, s.velocity @ rot.T, s.acceleration @ rot.T
        ref = flat_state(scenario.aircraft, s.t, p, v, a, scenario.wind(p, s.t))
        return Plan(ref, float(ev.cost[k]), bool(ev.feasible[k]), np.asarray(commands))


class LatentPlanner(_CommandPlanner):
    """The GA over the command VAE's latent vector (``budget`` flights per plan)."""

    def __init__(
        self, vae: ConditionalVAE, cfg: SimConfig, budget: int = 3_000, cl_margin: float | None = None
    ) -> None:
        super().__init__(vae, cfg)
        self.budget, self.cl_margin = budget, cl_margin
        self.recorder: list | None = None  # a list: every plan the GA wins is appended (to distill it in flight)

    def __call__(self, scenario: SoaringScenario, rng: np.random.Generator, start: Start | None = None) -> Plan:
        from geneticwing.physvae import command_latent_plan, fly

        context, cfg, problem = self._problem(scenario)
        decoder, rest, z_rest = self._in_flight(start, context, cfg)
        seeds = np.zeros((1, self.vae.latent_dim))
        if z_rest is not None:
            seeds = np.vstack([seeds, z_rest])
        ev, commands, x = command_latent_plan(decoder, context, cfg, problem, self.budget, rng, seeds)
        if rest is not None:  # carrying on with the plan being flown is a candidate too
            carry = fly(rest, context, cfg, problem)
            if carry.fitness[0] < ev.fitness[0]:
                return self._to_world(carry, 0, scenario, rest[0])
        if self.recorder is not None:
            self.recorder.append(
                {
                    "context": context,
                    "state": state_features(scenario, start),
                    "x": x,
                    "fitness": float(ev.fitness[0]),
                    "cost": float(ev.cost[0]),
                }
            )
        return self._to_world(ev, 0, scenario, commands)


class PriorPlanner(_CommandPlanner):
    """The best of ``samples`` prior samples of the command VAE, flown in the belief: no search."""

    def __init__(self, vae: ConditionalVAE, cfg: SimConfig, samples: int = 64, cl_margin: float | None = None) -> None:
        super().__init__(vae, cfg)
        self.samples, self.cl_margin = samples, cl_margin

    def __call__(self, scenario: SoaringScenario, rng: np.random.Generator, start: Start | None = None) -> Plan:
        from geneticwing.physvae import fly

        context, cfg, problem = self._problem(scenario)
        decoder, rest, z_rest = self._in_flight(start, context, cfg)
        z = rng.standard_normal((self.samples, self.vae.latent_dim))
        candidates = decoder.decode(z if z_rest is None else np.vstack([z, z_rest]), context)
        if rest is not None:
            candidates = np.vstack([candidates, rest])
        ev = fly(candidates, context, cfg, problem)
        k = int(np.argmin(ev.fitness))
        return self._to_world(ev, k, scenario, candidates[k])


class DistilledPlanner(_CommandPlanner):
    """The best of ``samples`` points from the generator distilled from the latent GA, flown in the belief.

    ``flow`` is the :class:`~geneticwing.student.FlowMatchingStudent` of
    ``scenarios/phase6_distill.py``: it samples points of the GA's unit box,
    which the command VAE decodes. No search: about 0.2 s per plan.
    """

    def __init__(
        self,
        vae: ConditionalVAE,
        cfg: SimConfig,
        flow: FlowMatchingStudent,
        samples: int = 64,
        cl_margin: float | None = None,
    ) -> None:
        super().__init__(vae, cfg)
        self.flow, self.samples, self.cl_margin = flow, samples, cl_margin

    def __call__(self, scenario: SoaringScenario, rng: np.random.Generator, start: Start | None = None) -> Plan:
        from geneticwing.latent import to_latent
        from geneticwing.physvae import fly

        context, cfg, problem = self._problem(scenario)
        decoder, rest, z_rest = self._in_flight(start, context, cfg)
        condition = context
        if getattr(self.flow, "context_dim", 6) > len(context):  # a generator distilled in flight also sees the state
            condition = np.concatenate([context, state_features(scenario, start)])
        z = to_latent(self.flow.sample(condition, self.samples, rng=rng))
        candidates = decoder.decode(z if z_rest is None else np.vstack([z, z_rest]), context)
        if rest is not None:
            candidates = np.vstack([candidates, rest])
        ev = fly(candidates, context, cfg, problem)
        k = int(np.argmin(ev.fitness))
        return self._to_world(ev, k, scenario, candidates[k])


def load_distilled(path: str | Path, latent_dim: int, context_dim: int = 6) -> FlowMatchingStudent:
    """The distilled generator saved by ``phase6_distill.py`` (``distilled_flow.pt``), on the CPU.

    ``latent_dim`` is the command VAE's. The file's own context length is used
    when it holds one; ``context_dim`` is for older files.
    """
    import torch

    from geneticwing.student import FlowMatchingStudent

    state = torch.load(path, weights_only=False, map_location="cpu")
    return FlowMatchingStudent.from_state(
        state, latent_dim, state.get("context_dim", context_dim), state.get("width", 256), state.get("depth", 3)
    )


# -- the loop ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class LoopConfig:
    """How a closed-loop flight is flown: duration, replanning period, tracker, and the airframe that flies it."""

    duration: float = 60.0  # s
    replan_every: float | None = 10.0  # s; None = plan once and fly it (open loop)
    dt: float = 0.02  # s, tracker step
    # The autopilot: motor, angle-of-attack protection at the nominal C_L margin, bank kept under the 45 deg limit.
    # Its thrust_max None: the situation's motor (a motorless climb, flown unpowered, keeps the SB-XC's 15 N).
    tracker: TrackerConfig = field(
        default_factory=lambda: TrackerConfig(powered=True, thrust_max=None, cl_max_fraction=0.9, bank_max_deg=40.0)
    )
    inner_wing_protection: float | None = None  # with a strip wing: keep every section below this fraction of its stall
    # A geneticwing.sixdof.SixDofAirframe: fly the plans with the 6-DOF airframe and its autopilot instead of the
    # point mass (the planners still plan with the point mass); or any object with make_plant(gains), such as
    # geneticwing.gzplant.GazeboAirframe (the advanced_plane as Gazebo flies it, propeller and servos included).
    sixdof: object | None = None
    sixdof_gains: object | None = None
    # The path tracker for the 6-DOF airframe (None: geneticwing.sixdof.sixdof_tracker(), softer lateral and speed loops
    # tuned for its slower roll; the point mass keeps `tracker`).
    sixdof_tracker: TrackerConfig | None = None


@dataclass
class Flight:
    """A flown closed loop: the trajectory, its score in the real air, and the plans behind it."""

    state: FlatState  # (1, N) samples, world frame, real air
    evaluation: Evaluation  # real air, nominal constraints, normalized by the flight's duration
    stalled: bool  # the C_L (6-DOF: the angle of attack) or a wing section beyond its stall limit at some point
    plans: list[Plan]
    plan_seconds: list[float]  # s of wall clock per plan
    violated: list[str]  # constraints exceeded by more than FLIGHT_TOLERANCE, and "diverged" for a NaN state
    sixdof: dict | None = (
        None  # 6-DOF flights: angle of attack (and its margin and stall angles), sideslip, roll rate, surfaces
    )

    @property
    def feasible(self) -> bool:
        return not self.violated


# A flown constraint counts as violated beyond 0.1 % of its scale (weight, C_L max...):
# a motor saturated at its limit, or a C_L held at the protection, is not a violation.
FLIGHT_TOLERANCE = 1e-3


def stall_flags(problem: SoaringProblem, state: FlatState) -> np.ndarray:
    """Whether each flight of a batch ``(P, N)`` stalls, as booleans ``(P,)``: mean C_L beyond C_L max, or a strip
    of the wing beyond its section stall."""
    sc, ac = problem.scenario, problem.scenario.aircraft
    stalled = np.max(state.cl, axis=-1) > ac.cl_max
    if sc.strip_wing is not None:
        loads = turn_loads(sc.strip_wing, ac, state.airspeed, state.bank, state.cl)
        stalled |= np.max(loads.cl_max_local, axis=-1) > sc.strip_wing.local_cl_max
    return stalled


def airframe_envelope(
    plant: SixDofPlant | GazeboPlant, problem: SoaringProblem, state: FlatState, hinges: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], bool, dict[str, float]]:
    """A 6-DOF flight's C_L margin, bank and stall, read on the airframe itself rather than on the point mass.

    The point mass stalls at its trimmed C_L max (0.87 for the Advanced Plane, the tail's download included); the
    6-DOF wing reaches higher C_L transiently (pitch rate, a thermal's edge raising the angle of attack) and stalls
    at the angle of its lift curve's maximum. So ``cl`` becomes the angle of attack beyond the one where the lift
    curve reaches the scenario's fraction (``cl_margin``) of its maximum, the same 10 % margin on the airframe's
    own curve; ``bank`` the roll angle the autopilot flies; and the flight stalls when the angle of attack passes
    the maximum's (a strip wing's sections are still checked on the point-mass loads). Returns the new hinges,
    the stall flag and the angles used (degrees).
    """
    af, sc = plant.af, problem.scenario
    n = state.t.shape[-1]

    # One sample per tracker step, at the step's start; the last sample repeats the one before.
    def logged(key: str) -> np.ndarray:
        x = np.asarray(plant.log[key], dtype=float).reshape(len(plant.log[key]), -1)[:, 0]
        return np.concatenate([x, np.full(n - x.size, x[-1] if x.size else np.nan)])[None]

    alpha, phi = logged("alpha"), logged("phi")
    peak = af.alpha_cl_max
    curve = np.linspace(0.0, peak, 2001)
    alpha_margin = float(curve[np.searchsorted(af.static_cl(curve), sc.cl_margin * float(af.static_cl(peak)))])
    bank_max = np.radians(sc.bank_max_deg)
    hinges = {**hinges, "cl": (alpha - alpha_margin) / alpha_margin, "bank": (np.abs(phi) - bank_max) / bank_max}
    stalled = bool(np.max(alpha) > peak)
    if sc.strip_wing is not None:
        loads = turn_loads(sc.strip_wing, sc.aircraft, state.airspeed, state.bank, state.cl)
        stalled |= bool(np.max(loads.cl_max_local) > sc.strip_wing.local_cl_max)
    return (
        hinges,
        stalled,
        dict(alpha_margin_deg=float(np.degrees(alpha_margin)), alpha_stall_deg=float(np.degrees(peak))),
    )


def fly_closed_loop(
    situation: SoaringScenario,
    air: WindField,
    belief: Belief,
    planner: Planner,
    config: LoopConfig = LoopConfig(),
    rng: np.random.Generator | None = None,
    initial: tuple[np.ndarray, np.ndarray, float, float, float] | None = None,
    on_segment: Callable[[float, FlatState], Belief | None] | None = None,
) -> Flight:
    """Fly ``situation`` in ``air`` for ``config.duration`` seconds, replanning in ``belief``.

    ``air`` and ``belief`` are on the flight's clock (zero at the start) and in the
    world frame (ENU). The flight ends early when a plan's end point is passed before
    its segment is over.

    ``initial = (velocity, acceleration, C_L, bank, thrust)`` (m/s relative to the
    ground, m/s^2, rad, N) starts the flight from a state reached in flight (a
    cross-country climb) instead of level flight; the first plan then starts from it too.

    ``on_segment(t0, segment)``, called after every flown segment (whose clock starts
    at zero at the flight's ``t0``), may return a new :class:`Belief` for the next
    plan: an estimator of the thermal fed by what the aircraft measured on the way.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    ac = situation.aircraft
    if config.tracker.thrust_max is None:
        motor = situation.thrust_max if situation.thrust_max > 0.0 else MOTOR_THRUST
        config = replace(config, tracker=replace(config.tracker, thrust_max=motor))
    thrust_max = config.tracker.thrust_max
    p = np.asarray(situation.start, dtype=float)
    h = np.radians(situation.heading_deg)
    v = situation.airspeed * np.array([np.sin(h), np.cos(h), 0.0]) + air(p, 0.0)
    a, start, attitude = None, None, None
    if initial is not None:
        v, a = np.asarray(initial[0], dtype=float), np.asarray(initial[1], dtype=float)
        attitude = (float(initial[2]), float(initial[3]))
        start = Start(attitude[0], attitude[1], float(initial[4]))
    wing = situation.strip_wing
    extra_drag = None if wing is None else (lambda va, bank, cl: turn_loads(wing, ac, va, bank, cl).extra_drag)
    cl_limit = None
    if wing is not None and config.inner_wing_protection is not None:
        cl_limit = lambda va, bank, cl: protected_cl(wing, ac, va, bank, cl, config.inner_wing_protection)  # noqa: E731
    plant, tracker = None, config.tracker
    if config.sixdof is not None:
        from geneticwing.sixdof import AutopilotGains, SixDofPlant, sixdof_tracker

        if hasattr(config.sixdof, "make_plant"):  # e.g. geneticwing.gzplant.GazeboAirframe
            plant = config.sixdof.make_plant(config.sixdof_gains)
        else:
            plant = SixDofPlant(config.sixdof, config.sixdof_gains or AutopilotGains())
        # the tracker computes C_L and thrust for `ac`: the rigid body must be that aircraft
        if abs(plant.af.mass - ac.mass) > 0.02 * ac.mass or abs(plant.af.area - ac.wing_area) > 0.02 * ac.wing_area:
            raise ValueError(
                f"the 6-DOF airframe ({plant.af.name}: {plant.af.mass:.3g} kg, {plant.af.area:.3g} m^2) "
                f"is not the situation's aircraft ({ac.name}: {ac.mass:.3g} kg, {ac.wing_area:.3g} m^2)"
            )
        tracker = config.sixdof_tracker or sixdof_tracker(config.tracker)
    t0, pieces, plans, seconds = 0.0, [], [], []
    while config.duration - t0 > 2.0 * config.dt:
        tic = time.perf_counter()
        left = config.duration - t0
        plan = planner(belief_scenario(situation, belief, t0, p, v, a, min(left, situation.horizon)), rng, start)
        seconds.append(time.perf_counter() - tic)
        plans.append(plan)
        span = left if config.replan_every is None else min(config.replan_every, left)
        seg = simulate_tracking(
            ac,
            plan.reference,
            Shifted(air, t0),
            p,
            v,
            tracker,
            dt=config.dt,
            max_duration=span,
            initial_attitude=attitude,
            extra_drag=extra_drag,
            cl_limit=cl_limit,
            plant=plant,
        )
        pieces.append((seg, t0))
        if on_segment is not None:
            updated = on_segment(t0, seg)
            if updated is not None:
                belief = updated
        p, v, a = seg.position[-1], seg.velocity[-1], seg.acceleration[-1]
        attitude = (float(seg.cl[-1]), float(seg.bank[-1]))
        start = Start(
            attitude[0], attitude[1], float(np.clip(seg.thrust_required[-1], 0.0, thrust_max)), plan, float(seg.t[-1])
        )
        t0 += float(seg.t[-1])
        if seg.t[-1] < span - 1.5 * config.dt:  # the plan ended before the segment did
            break

    # Stitch the segments: each one starts where the previous ended.
    t = np.concatenate([piece.t[(i > 0) :] + t_start for i, (piece, t_start) in enumerate(pieces)])
    pos, vel, acc = (
        np.concatenate([getattr(piece, name)[(i > 0) :] for i, (piece, _) in enumerate(pieces)])
        for name in ("position", "velocity", "acceleration")
    )
    state = flat_state(ac, t[None], pos[None], vel[None], acc[None], air(pos, t)[None])
    if plant is not None:  # score the thrust commanded to the motor, not the point mass's reading of the flight
        spent = np.concatenate([piece.thrust_required[(i > 0) :] for i, (piece, _) in enumerate(pieces)])
        state = replace(state, thrust_required=spent[None])
    problem = SoaringProblem(replace(situation, wind=air, horizon=float(t[-1])))
    ev = problem.score(state)
    hinges = problem.hinges(state)
    stalled, sixdof = bool(stall_flags(problem, state)[0]), None
    if plant is not None:  # C_L margin, bank and stall on the airframe's own angle of attack and roll
        hinges, stalled, angles = airframe_envelope(plant, problem, state, hinges)
        sixdof = {**plant.summary(), **angles}
    violated = [name for name in SoaringProblem.CONSTRAINTS if np.max(hinges[name]) > FLIGHT_TOLERANCE]
    # NaN compares false with every limit: a flight whose state blew up would pass them all, so it is lost
    if not (
        all(np.all(np.isfinite(x)) for x in (state.position, state.velocity, state.acceleration))
        and np.isfinite(ev.cost[0])
    ):
        violated.append("diverged")
    return Flight(state, ev, stalled, plans, seconds, violated, sixdof)
