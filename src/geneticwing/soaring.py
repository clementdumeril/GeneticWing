"""Soaring problems: genome, flat evaluation and energy fitness, batched over a population.

Genome
------
A trajectory is a clamped B-spline over a fixed horizon. Its first three
control points are fixed by the initial state; every later control point is
placed "turtle style" from the previous one, by three genes:

* a turn rate ``omega`` (heading change = ``omega`` times the step duration,
  so a constant rate is a constant-curvature turn even where the clamped
  spline's steps shorten),
* a ground speed ``V`` (step length = ``V`` times the Greville spacing),
* a path angle ``gamma`` (climb or descent).

A circle is a run of equal turn rates and a straight glide is zeros, so
random genomes already look like flyable paths, and crossover swaps whole
manoeuvre segments. Genes are normalized to [0, 1] for the optimizers.

Fitness
-------
The energy objective of the GeneticWing design document, in joules:

    net = E_prop - m g (E_spec(T) - E_spec(0)) / eta
    E_prop = int max(0, T_req) V_a dt / eta

i.e. onboard energy spent by the motor minus the specific energy stored in
the airframe (valued at what the motor would have paid for it). It is
normalized by the energy of level cruise at best L/D over the same horizon,
so ``cost = 1`` is "flew level with the motor" and ``cost < 0`` is a net gain.

Constraints (thrust range, C_L margin, airspeed, bank, load factor, altitude,
terrain, mission) are hinge functions, positive when violated. Ranking uses
Deb's feasibility rules: any feasible trajectory beats any infeasible one,
and infeasible ones are ranked by total violation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from geneticwing.aircraft import Aircraft
from geneticwing.flatness import FlatState, flat_state
from geneticwing.spline import ClampedBSpline
from geneticwing.strip import StripWing, TurnLoads, turn_loads
from geneticwing.wind.base import WindField

INFEASIBLE_OFFSET = 1e3  # added to the violation, so an infeasible fitness stays above any feasible cost


@dataclass(frozen=True)
class LoiterMission:
    """Stay within ``radius`` (m) of ``center`` for the whole horizon.

    With a ``drift`` (m/s) the circle moves: centred on ``center + drift * t``. A circle drifting with the
    thermal's drift follows the thermal (the weather family's mission: climb in the thermal wherever the wind
    carries it); a still one is a fixed area."""

    center: tuple[float, float]
    radius: float
    drift: tuple[float, float] = (0.0, 0.0)

    def center_at(self, t: ArrayLike) -> np.ndarray:
        """Centre (m) at times ``t`` (s), shape ``(...)`` -> ``(..., 2)``."""
        return np.asarray(self.center, float) + np.asarray(t, float)[..., None] * np.asarray(self.drift, float)


@dataclass(frozen=True)
class GoalMission:
    """End the horizon within ``radius`` (m) of ``goal``."""

    goal: tuple[float, float]
    radius: float


@dataclass(frozen=True)
class SoaringScenario:
    """One planning problem: aircraft, air, initial state, mission, limits and discretization.

    Positions are ENU in metres. The aircraft's own ``max_thrust`` is not used
    by the planners: the motor limit is ``thrust_max``.
    """

    name: str
    aircraft: Aircraft
    wind: WindField
    start: tuple[float, float, float]  # m
    heading_deg: float  # compass heading of the initial air velocity
    airspeed: float  # initial airspeed, m/s, level flight
    horizon: float  # s
    mission: LoiterMission | GoalMission
    thrust_max: float  # N, motor available on top of the airframe
    z_min: float = 30.0  # m
    clearance: Callable[[np.ndarray], np.ndarray] | None = None  # signed distance to terrain, m
    clearance_min: float = 15.0  # m
    n_control: int = 24
    degree: int = 5
    n_samples: int = 150
    turn_rate_max_deg: float = 30.0  # deg/s; 20 m circles at 9 m/s need about 26 deg/s
    climb_max_deg: float = 12.0
    ground_speed_bounds: tuple[float, float] = (4.0, 22.0)
    airspeed_max: float = 25.0
    cl_margin: float = 0.9
    bank_max_deg: float = 45.0
    load_max: float = 2.5
    turn_radius_min: float | None = None  # m, coordinated-turn radius V_a^2 / (g tan|bank|); None = no limit
    strip_wing: StripWing | None = None  # span-resolved turn loads: inner-wing stall, ailerons, aileron drag
    brake_capacity: float = 0.05  # fraction of weight the airframe can shed (spoilers, slips)
    efficiency: float = 0.5  # propulsive efficiency
    ks_sharpness: float = 200.0  # KS aggregation of time-series constraints (conservative by log(N) / rho)
    # A plan made in flight starts from the state reached (closed loop, geneticwing.closedloop):
    initial_velocity: tuple[float, float, float] | None = None  # m/s, ground frame; None = level at `airspeed`
    initial_acceleration: tuple[float, float, float] | None = None  # m/s^2; None = straight and steady


@dataclass
class Evaluation:
    """Per-individual results, each ``(P,)`` unless noted."""

    cost: np.ndarray  # normalized net energy, 1 = level cruise on the motor
    net_energy: np.ndarray  # J
    propulsive_energy: np.ndarray  # J
    stored_energy: np.ndarray  # J, m g delta E_spec
    altitude_gain: np.ndarray  # m
    violation: np.ndarray  # sum over constraints of mean squared and peak hinge, 0 when feasible
    constraints: np.ndarray  # (P, C), KS-aggregated in the order of CONSTRAINTS, feasible when <= 0
    fitness: np.ndarray  # Deb ranking key, lower is better
    state: FlatState | None = field(default=None, repr=False)

    @property
    def feasible(self) -> np.ndarray:
        return self.violation <= 0.0


class SoaringProblem:
    """Batched decoding and evaluation of genomes for one scenario.

    A genome has ``dim = 3 (n_control - 3)`` genes, ordered ``omega, V, gamma``
    (rad/s, m/s, rad) for each free control point in turn. ``P`` is the
    population size and ``N`` the scenario's ``n_samples``.
    """

    CONSTRAINTS = (
        "thrust_max",
        "brake",
        "cl",
        "airspeed_max",
        "bank",
        "load",
        "turn_radius",
        "wing_stall",
        "aileron",
        "altitude",
        "terrain",
        "mission",
    )

    def __init__(self, scenario: SoaringScenario) -> None:
        self.scenario = sc = scenario
        ac = sc.aircraft
        self.spline = ClampedBSpline(sc.n_control, sc.degree)
        self.tau = np.linspace(0.0, 1.0, sc.n_samples)
        self.t = self.tau * sc.horizon
        self._bases = [self.spline.basis(self.tau, k) / sc.horizon**k for k in range(3)]

        # Initial state: level flight at the given airspeed and heading, through the wind,
        # unless the scenario gives the state reached in flight.
        h = np.radians(sc.heading_deg)
        v_air = sc.airspeed * np.array([np.sin(h), np.cos(h), 0.0])
        p0 = np.asarray(sc.start, dtype=float)
        self.v0 = v_air + sc.wind(p0, 0.0) if sc.initial_velocity is None else np.asarray(sc.initial_velocity, float)
        a0 = np.zeros(3) if sc.initial_acceleration is None else np.asarray(sc.initial_acceleration, float)
        self.fixed = self.spline.initial_control_points(p0, self.v0, a0, sc.horizon)
        self.n_free = sc.n_control - 3
        self.dim = 3 * self.n_free
        steps = np.diff(self.spline.greville) * sc.horizon
        self.step_durations = steps[2:]  # c_2 -> c_3, ..., c_{n-2} -> c_{n-1}
        d = self.fixed[2] - self.fixed[1]
        self.heading0 = float(np.arctan2(d[1], d[0]))  # math angle from +x

        turn, climb = np.radians(sc.turn_rate_max_deg), np.radians(sc.climb_max_deg)
        v_lo, v_hi = sc.ground_speed_bounds
        self.lower = np.tile([-turn, v_lo, -climb], self.n_free)
        self.upper = np.tile([turn, v_hi, climb], self.n_free)

        best_drag = ac.weight / ac.max_glide_ratio
        self.reference_energy = best_drag * ac.min_drag_airspeed * sc.horizon / sc.efficiency

    # -- genome -----------------------------------------------------------------
    def to_physical(self, x: np.ndarray) -> np.ndarray:
        """Normalized genes ``(..., dim)``, clipped to [0, 1] -> rad/s, m/s and rad."""
        return self.lower + np.clip(x, 0.0, 1.0) * (self.upper - self.lower)

    def to_normalized(self, genes: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`to_physical`, without clipping."""
        return (genes - self.lower) / (self.upper - self.lower)

    def straight_genome(self) -> np.ndarray:
        """Normalized genome ``(dim,)`` continuing the initial velocity in a straight line."""
        speed = np.linalg.norm(self.v0)
        gamma = np.arcsin(self.v0[2] / speed)
        genes = np.tile([0.0, speed, gamma], self.n_free)
        return np.clip(self.to_normalized(genes), 0.0, 1.0)

    def decode(self, x: np.ndarray) -> np.ndarray:
        """Normalized genomes ``(P, dim)`` -> control points ``(P, n_control, 3)``."""
        g = self.to_physical(np.atleast_2d(x)).reshape(-1, self.n_free, 3)
        heading = self.heading0 + np.cumsum(g[..., 0] * self.step_durations, axis=-1)
        step = g[..., 1] * self.step_durations
        cos_gamma = np.cos(g[..., 2])
        increments = np.stack(
            [step * cos_gamma * np.cos(heading), step * cos_gamma * np.sin(heading), step * np.sin(g[..., 2])],
            axis=-1,
        )
        free = self.fixed[2] + np.cumsum(increments, axis=1)
        fixed = np.broadcast_to(self.fixed, (free.shape[0], 3, 3))
        return np.concatenate([fixed, free], axis=1)

    # -- evaluation ---------------------------------------------------------------
    def flat(self, x: np.ndarray) -> FlatState:
        """Flat state of normalized genomes ``(P, dim)`` in the scenario's wind, sampled at ``self.t``: ``(P, N)``."""
        cp = self.decode(x)
        p, v, a = (np.einsum("nm,pmd->pnd", b, cp) for b in self._bases)
        t = np.broadcast_to(self.t, p.shape[:-1])
        return flat_state(self.scenario.aircraft, t, p, v, a, self.scenario.wind(p, t))

    def thrust_and_loads(self, s: FlatState) -> tuple[np.ndarray, TurnLoads | None]:
        """Thrust the trajectory needs (N), including aileron drag when the strip wing is on, and the turn loads
        (None without a strip wing)."""
        sc = self.scenario
        if sc.strip_wing is None:
            return s.thrust_required, None
        loads = turn_loads(sc.strip_wing, sc.aircraft, s.airspeed, s.bank, s.cl)
        return s.thrust_required + loads.extra_drag, loads

    def hinges(self, s: FlatState) -> dict[str, np.ndarray]:
        """Normalized constraint functions by name, positive when violated.

        Each is ``(P, N)``, except the mission of a :class:`GoalMission`, ``(P, 1)``: it
        applies to the last sample only. Constraints that are off are -1 throughout.
        """
        sc, ac = self.scenario, self.scenario.aircraft
        w = ac.weight
        p = s.position
        thrust, loads = self.thrust_and_loads(s)
        h = {
            "thrust_max": (thrust - sc.thrust_max) / w,
            "brake": (-thrust - sc.brake_capacity * w) / w,
            "cl": (s.cl - sc.cl_margin * ac.cl_max) / ac.cl_max,
            "airspeed_max": (s.airspeed - sc.airspeed_max) / sc.airspeed_max,
            "bank": (np.abs(s.bank) - np.radians(sc.bank_max_deg)) / np.radians(sc.bank_max_deg),
            "load": (s.load_factor - sc.load_max) / sc.load_max,
            "altitude": (sc.z_min - p[..., 2]) / 50.0,
        }
        if sc.clearance is not None:
            h["terrain"] = (sc.clearance_min - sc.clearance(p)) / 50.0
        else:
            h["terrain"] = np.full(p.shape[:-1], -1.0)
        if sc.turn_radius_min is not None:
            # R = V^2 / (g tan|bank|) >= R_min  <=>  g tan|bank| <= V^2 / R_min
            h["turn_radius"] = (ac.g * np.tan(np.abs(s.bank)) - s.airspeed**2 / sc.turn_radius_min) / ac.g
        else:
            h["turn_radius"] = np.full(p.shape[:-1], -1.0)
        if loads is not None:
            h["wing_stall"] = (loads.cl_max_local - sc.cl_margin * ac.cl_max) / ac.cl_max
            h["aileron"] = (np.abs(loads.aileron) - sc.strip_wing.aileron_cl_max) / sc.strip_wing.aileron_cl_max
        else:
            h["wing_stall"] = np.full(p.shape[:-1], -1.0)
            h["aileron"] = np.full(p.shape[:-1], -1.0)
        m = sc.mission
        if isinstance(m, LoiterMission):
            r = np.linalg.norm(p[..., :2] - m.center_at(np.broadcast_to(s.t, p.shape[:-1])), axis=-1)
            h["mission"] = (r - m.radius) / m.radius
        else:
            d = np.linalg.norm(p[..., -1, :2] - np.asarray(m.goal), axis=-1)
            h["mission"] = ((d - m.radius) / m.radius)[..., None]
        return h

    def evaluate(self, x: np.ndarray, keep_state: bool = False) -> Evaluation:
        """Decode and score normalized genomes ``(P, dim)``; ``keep_state`` keeps the trajectories in the result."""
        return self.score(self.flat(x), keep_state)

    def score(self, s: FlatState, keep_state: bool = False) -> Evaluation:
        """Energy and constraints of any batch of trajectories sampled on ``s.t``.

        Planned trajectories and simulated flights are scored by the same code.
        """
        sc, ac = self.scenario, self.scenario.aircraft
        thrust, _ = self.thrust_and_loads(s)
        power = np.maximum(thrust, 0.0) * s.airspeed / sc.efficiency
        propulsive = np.trapezoid(power, s.t, axis=-1)
        e_spec = s.position[..., 2] + s.airspeed**2 / (2.0 * ac.g)
        stored = ac.weight * (e_spec[..., -1] - e_spec[..., 0])
        net = propulsive - stored / sc.efficiency
        cost = net / self.reference_energy

        hinges = self.hinges(s)
        violation = np.zeros(cost.shape)
        aggregated = []
        for name in self.CONSTRAINTS:
            hv = hinges[name]
            positive = np.maximum(hv, 0.0)
            violation += np.mean(positive**2, axis=-1) + np.max(positive, axis=-1)
            rho = sc.ks_sharpness
            peak = np.max(hv, axis=-1, keepdims=True)
            aggregated.append(peak[..., 0] + np.log(np.sum(np.exp(rho * (hv - peak)), axis=-1)) / rho)
        constraints = np.stack(aggregated, axis=-1)
        fitness = np.where(violation <= 0.0, cost, INFEASIBLE_OFFSET + violation)
        return Evaluation(
            cost=cost,
            net_energy=net,
            propulsive_energy=propulsive,
            stored_energy=stored,
            altitude_gain=s.position[..., -1, 2] - s.position[..., 0, 2],
            violation=violation,
            constraints=constraints,
            fitness=fitness,
            state=s if keep_state else None,
        )

    def fitness(self, x: np.ndarray) -> np.ndarray:
        """Ranking key ``(P,)`` for the evolutionary optimizers, lower is better."""
        return self.evaluate(x).fitness
