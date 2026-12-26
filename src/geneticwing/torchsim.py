"""Differentiable, batched point-mass simulator in PyTorch, for the physics decoder.

The physics decoder of :mod:`geneticwing.physvae` does not output positions:
it outputs commands (lift coefficient, bank, thrust) at a few knots, and this
simulator turns them into a trajectory. The commands are squashed into their
limits, and a load limiter caps the lift coefficient at every step, so C_L,
bank, thrust and load factor cannot break their constraints, whatever the
network outputs: dynamic feasibility holds by construction.

The model is the 3-DOF point mass of :mod:`geneticwing.simulation` (lift,
drag, thrust, gravity, wind; commands applied without attitude lag), and the
wind is the S1 family's (uniform wind plus one drifting thermal with Allen's
scaling), all in the canonical frame of :func:`geneticwing.benchmarks.canonical_scenario`:
a batch of different situations is simulated at once, each described by its
heading-frame context. Integration is RK4 (see
:func:`geneticwing.simulation.rk4_step`: explicit Euler injects energy in
turns, and a search exploits it). :func:`simulate_flights` is the NumPy twin
used by the searches: one situation, many command sequences, no gradients.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from geneticwing.aircraft import Aircraft
from geneticwing.benchmarks import (
    CRUISE_AIRSPEED,
    MOTOR_THRUST,
    WEATHER_CONTEXT_DIM,
    canonical_scenario,
    heading_context_raw,
)
from geneticwing.simulation import aerodynamic_acceleration, rk4_step
from geneticwing.wind.base import WindField
from geneticwing.wind.thermal import _GAUSSIAN_DISK_MEAN, ALLEN_K, ALLEN_R1R2

N_COMMANDS = 3  # lift coefficient, bank, thrust


@dataclass(frozen=True)
class SimConfig:
    """Flight length, command knots and command limits of the simulator.

    The defaults are the SB-XC's motor and cruise airspeed and the scenarios'
    nominal limits; :meth:`geneticwing.benchmarks.Platform.sim_config` builds
    the one of another aircraft or with the teacher's margins.
    """

    aircraft: Aircraft
    horizon: float = 60.0  # s
    dt: float = 0.2  # s, integration step
    knots: int = 31  # command knots over the horizon (every 2 s)
    initial_airspeed: float = CRUISE_AIRSPEED  # m/s, level along +x
    thrust_max: float = MOTOR_THRUST  # N
    cl_limit: float = 0.9  # fraction of cl_max, as the scenario's constraint
    bank_max_deg: float = 45.0
    load_max: float = 2.5
    safety: float = 0.99  # commands stay just inside the constraints
    z_i: float = 1000.0  # m, convective layer depth of the S1 family's thermals (a weather context has its own)

    @property
    def n_steps(self) -> int:
        return int(round(self.horizon / self.dt))

    @property
    def times(self) -> np.ndarray:
        """Sample times ``(n_steps + 1,)``, s."""
        return np.arange(self.n_steps + 1) * self.dt


def commands_from_raw(raw: torch.Tensor, cfg: SimConfig) -> torch.Tensor:
    """Unbounded network outputs ``(B, knots, 3)`` -> C_L, bank (rad), thrust (N) within limits."""
    ac = cfg.aircraft
    cl = cfg.safety * cfg.cl_limit * ac.cl_max * torch.sigmoid(raw[..., 0])
    bank = cfg.safety * np.radians(cfg.bank_max_deg) * torch.tanh(raw[..., 1])
    thrust = cfg.thrust_max * torch.sigmoid(raw[..., 2])
    return torch.stack([cl, bank, thrust], dim=-1)


def _thermal_updraft(
    p: torch.Tensor, t: float, center: torch.Tensor, drift: torch.Tensor, w_star: torch.Tensor, z_i: float
) -> torch.Tensor:
    """Torch twin of the Gaussian :class:`~geneticwing.wind.thermal.Thermal`, for a batch of thermals ``(B,)``."""
    z = p[..., 2]
    ratio = torch.clamp(z / z_i, min=1e-6)
    cbrt = ratio ** (1.0 / 3.0)
    mean = torch.clamp(w_star * cbrt * (1.0 - 1.1 * ratio), min=0.0)
    outer = torch.clamp(0.102 * cbrt * (1.0 - 0.25 * ratio) * z_i, min=10.0)
    c = center + drift * t
    d2 = torch.sum((p[..., :2] - c) ** 2, dim=-1)
    w = mean / _GAUSSIAN_DISK_MEAN * torch.exp(-d2 / (outer / 2.0) ** 2)
    return torch.where((z > 0.0) & (z < z_i), w, torch.zeros_like(w))


def _allen_updraft(
    p: torch.Tensor, t: float, center: torch.Tensor, drift: torch.Tensor, w_star: torch.Tensor, z_i: torch.Tensor
) -> torch.Tensor:
    """Torch twin of :func:`geneticwing.wind.thermal.allen_updraft` plus the environment's sink
    (:class:`~geneticwing.wind.thermal.EnvironmentSink`), for a batch of thermals ``(B,)``."""
    z = p[..., 2]
    ratio = torch.clamp(z / z_i, min=1e-6)
    cbrt = ratio ** (1.0 / 3.0)
    w_bar = w_star * cbrt * (1.0 - 1.1 * ratio)
    r2 = torch.clamp(0.102 * cbrt * (1.0 - 0.25 * ratio) * z_i, min=10.0)
    r1r2 = torch.where(r2 < 600.0, 0.0011 * r2 + 0.14, torch.full_like(r2, 0.8))
    r1 = r1r2 * r2
    w_peak = 3.0 * w_bar * (r2**3 - r2**2 * r1) / (r2**3 - r1**3)
    table = torch.as_tensor(ALLEN_R1R2, dtype=p.dtype, device=p.device)
    k = torch.as_tensor(ALLEN_K, dtype=p.dtype, device=p.device)[
        torch.argmin(torch.abs(r1r2[..., None] - table), dim=-1)
    ]
    c = center + drift * t
    r = torch.sqrt(torch.sum((p[..., :2] - c) ** 2, dim=-1) + 1e-9)
    rr = r / r2
    shape = torch.clamp(1.0 / (1.0 + (k[..., 0] * torch.abs(rr + k[..., 2])) ** k[..., 1]) + k[..., 3] * rr, min=0.0)
    ring = torch.where((r > r1) & (rr < 2.0), np.pi / 6.0 * torch.sin(np.pi * rr), torch.zeros_like(rr))
    s_wd = torch.where((ratio > 0.5) & (ratio <= 0.9), 2.5 * (ratio - 0.5), torch.zeros_like(ratio))
    w = shape * w_peak + torch.clamp(s_wd * ring, max=0.0) * w_bar
    # the sink between thermals, Allen's Eq. (20) density with r2 at 0.4 z_i
    density = 0.6 / (z_i * 0.102 * 0.4 ** (1.0 / 3.0) * 0.9 * z_i)
    frac = torch.clamp(density * np.pi * r2**2, 0.0, 0.5)
    w = w - frac * torch.clamp(w_bar, min=0.0) / (1.0 - frac)
    return torch.where((z > 0.0) & (z < z_i), w, torch.zeros_like(w))


class CanonicalWorld:
    """Wind of a batch of single-thermal situations in their canonical frames (S1 or weather family).

    ``contexts`` are normalized heading-frame contexts ``(B, 6)`` or ``(B, 7)``;
    the length tells the family. Called with positions ``(B, 3)`` (m) and a time
    (s), returns the air velocity ``(B, 3)`` (m/s).
    """

    def __init__(self, contexts: np.ndarray, cfg: SimConfig, device: str | torch.device = "cpu"):
        contexts = np.atleast_2d(contexts)
        raw = heading_context_raw(contexts)
        f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
        self.center = f(raw[:, 0:2])
        self.z0 = f(raw[:, 2])
        self.w_star = f(raw[:, 3])
        self.wind = f(raw[:, 4:6])
        self.weather = contexts.shape[1] == WEATHER_CONTEXT_DIM
        self.z_i = f(raw[:, 6]) if self.weather else None
        self.cfg = cfg

    def __call__(self, p: torch.Tensor, t: float) -> torch.Tensor:
        w = torch.zeros_like(p)
        w[..., :2] = self.wind
        if self.weather:
            w[..., 2] = _allen_updraft(p, t, self.center, self.wind, self.w_star, self.z_i)
        else:
            w[..., 2] = _thermal_updraft(p, t, self.center, self.wind, self.w_star, self.cfg.z_i)
        return w


def aero_acceleration(
    v_air: torch.Tensor, cl: torch.Tensor, bank: torch.Tensor, thrust: torch.Tensor, ac: Aircraft
) -> torch.Tensor:
    """Torch twin of :func:`geneticwing.simulation.aerodynamic_acceleration`, gravity included.

    Air-relative velocity ``(B, 3)`` (m/s), C_L, bank (rad) and thrust (N)
    ``(B,)`` -> inertial acceleration ``(B, 3)`` (m/s^2).
    """
    up = torch.zeros_like(v_air)
    up[..., 2] = 1.0
    speed = torch.clamp(torch.linalg.norm(v_air, dim=-1, keepdim=True), min=1e-3)
    v_hat = v_air / speed
    up_perp = up - torch.sum(up * v_hat, dim=-1, keepdim=True) * v_hat
    up_perp = up_perp / torch.clamp(torch.linalg.norm(up_perp, dim=-1, keepdim=True), min=1e-6)
    right = torch.linalg.cross(v_hat, up_perp, dim=-1)
    q_s = 0.5 * ac.rho * speed**2 * ac.wing_area
    cl, bank, thrust = cl[..., None], bank[..., None], thrust[..., None]
    lift = q_s * cl * (torch.cos(bank) * up_perp + torch.sin(bank) * right)
    drag = q_s * (ac.cd0 + ac.k * cl**2)
    return (lift + (thrust - drag) * v_hat) / ac.mass - ac.g * up


def _knot_weights(t: float, cfg: SimConfig) -> tuple[int, float]:
    """Index of the knot before ``t`` and the linear interpolation weight of the next one."""
    spacing = cfg.horizon / (cfg.knots - 1)
    j = min(int(t / spacing), cfg.knots - 2)
    return j, (t - j * spacing) / spacing


def simulate(
    commands: torch.Tensor, contexts: np.ndarray, cfg: SimConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fly bounded commands ``(B, knots, 3)`` in each situation's canonical frame (differentiable).

    Returns ``(t, p, v, a)``: times ``(N,)`` and tensors ``(B, N, 3)`` sampled at
    every step, with ``a`` the acceleration at each sample (the flat map of
    ``(p, v, a)`` then reproduces the commands exactly). Commands are C_L, bank
    (rad) and thrust (N), interpolated linearly between knots.
    """
    ac, device = cfg.aircraft, commands.device
    world = CanonicalWorld(contexts, cfg, device)
    batch = commands.shape[0]
    p = torch.zeros(batch, 3, device=device)
    p[:, 2] = world.z0
    v = torch.zeros(batch, 3, device=device)
    v[:, 0] = cfg.initial_airspeed
    v = v + world(p, 0.0)
    n_max_cl = cfg.safety * cfg.load_max * ac.weight

    def accel(pos: torch.Tensor, vel: torch.Tensor, time: float) -> torch.Tensor:
        j, w = _knot_weights(time, cfg)
        cmd = (1.0 - w) * commands[:, j] + w * commands[:, j + 1]
        v_air = vel - world(pos, time)
        q_s = 0.5 * ac.rho * torch.sum(v_air**2, dim=-1) * ac.wing_area
        cl = torch.minimum(cmd[:, 0], n_max_cl / torch.clamp(q_s, min=1e-3))  # load limiter
        return aero_acceleration(v_air, cl, cmd[:, 1], cmd[:, 2], ac)

    ps, vs, accs = [], [], []
    for k in range(cfg.n_steps + 1):
        p_next, v_next, a = rk4_step(accel, p, v, k * cfg.dt, cfg.dt)
        ps.append(p)
        vs.append(v)
        accs.append(a)
        p, v = p_next, v_next
    t = torch.as_tensor(cfg.times, dtype=torch.float32, device=device)
    return t, torch.stack(ps, dim=1), torch.stack(vs, dim=1), torch.stack(accs, dim=1)


def canonical_wind(context: np.ndarray, z_i: float = 1000.0) -> WindField:
    """The canonical situation's air, its thermal ``z_i`` deep (the family's 1000 m unless the planner is told)."""
    from dataclasses import replace

    from geneticwing.wind.thermal import Thermal

    wind = canonical_scenario(context).wind
    if z_i == 1000.0 or len(context) == WEATHER_CONTEXT_DIM:  # a weather context carries its own z_i
        return wind
    parts = [replace(c, z_i=float(z_i)) if isinstance(c, Thermal) else c for c in wind.components]
    out = parts[0]
    for c in parts[1:]:
        out = out + c
    return out


def simulate_flights(
    commands: np.ndarray, context: np.ndarray, cfg: SimConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """NumPy twin of :func:`simulate` for one situation and many command sequences ``(B, knots, 3)``.

    Returns the same ``(t, p, v, a)``, in double precision.
    """
    ac = cfg.aircraft
    wind = canonical_wind(context, cfg.z_i)
    commands = np.asarray(commands, dtype=float)
    batch = commands.shape[0]
    p = np.zeros((batch, 3))
    p[:, 2] = heading_context_raw(context)[2]
    v = np.zeros((batch, 3))
    v[:, 0] = cfg.initial_airspeed
    v = v + wind(p, 0.0)
    n_max_cl = cfg.safety * cfg.load_max * ac.weight

    def accel(pos: np.ndarray, vel: np.ndarray, time: float) -> np.ndarray:
        j, w = _knot_weights(time, cfg)
        cmd = (1.0 - w) * commands[:, j] + w * commands[:, j + 1]
        v_air = vel - wind(pos, time)
        q_s = 0.5 * ac.rho * np.sum(v_air**2, axis=-1) * ac.wing_area
        cl = np.minimum(cmd[:, 0], n_max_cl / np.maximum(q_s, 1e-3))  # load limiter
        return aerodynamic_acceleration(ac, v_air, cl, cmd[:, 1], cmd[:, 2])

    n = cfg.n_steps + 1
    ps, vs, accs = np.empty((batch, n, 3)), np.empty((batch, n, 3)), np.empty((batch, n, 3))
    for k in range(n):
        ps[:, k], vs[:, k] = p, v
        p, v, accs[:, k] = rk4_step(accel, p, v, k * cfg.dt, cfg.dt)
    return cfg.times, ps, vs, accs
