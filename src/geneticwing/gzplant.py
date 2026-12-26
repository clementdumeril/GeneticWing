"""The Gazebo advanced_plane (:mod:`geneticwing.gzplane`) flown by the autopilot of :mod:`geneticwing.sixdof`, for
``n`` aircraft at once.

:class:`GazeboPlant` has the interface of :class:`geneticwing.sixdof.SixDofPlant` (``begin``, ``step``,
``undo_step``, ``summary``), so the path tracker and the closed loop fly it unchanged; with ``n > 1`` every argument
and result gains a leading batch axis, all aircraft flying in the same air. The autopilot is the same C_L / bank
/ yaw loops, vectorized; its internal model is :func:`gazebo_airframe` (the same aerodynamics as the physics, with
Gazebo's mass, inertia, gravity and servos). Thrust commands (N) become the throttle whose steady rotor speed gives
them; the rotor's lag, drag and torque are the physics'.

The wind (thermals, turbulence) is sampled at the centre of gravity at every RK4 stage and enters the aerodynamics
as ``gust_b``; u, v, w are then ground-relative.

Frames: positions, velocities, accelerations and winds are ENU at the plant's interface (as everywhere outside
:mod:`~geneticwing.sixdof` and :mod:`~geneticwing.gzplane`), NED and body FRD inside. Aileron and rudder change sign
between the autopilot (:mod:`~geneticwing.sixdof`: positive rolls and yaws right) and the physics
(:mod:`~geneticwing.gzplane`: positive rolls and yaws left).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from geneticwing import gzplane as gz
from geneticwing.aircraft import Aircraft
from geneticwing.sixdof import AutopilotGains, SixDofAirframe, advanced_plane
from geneticwing.wind.base import WindField

if TYPE_CHECKING:
    from geneticwing.benchmarks import Platform


def gazebo_airframe() -> SixDofAirframe:
    """The autopilot's model of the Gazebo aircraft: :func:`geneticwing.sixdof.advanced_plane` with the mass,
    inertia, gravity and servos of :data:`geneticwing.gzplane.ADVANCED_PLANE`."""
    p = gz.ADVANCED_PLANE
    return replace(
        advanced_plane(),
        name="PX4 Advanced Plane (Gazebo)",
        mass=p["mass"],
        jx=p["Ixx"],
        jy=p["Iyy"],
        jz=p["Izz"],
        g=p["g"],
        rho=p["rho"],
        servo_time_constant=p["servo_tau"],
        deflection_max=tuple(p["act_max"]),
        thrust_max=p["motor_constant"] * p["omega_max"] ** 2,
    )


@dataclass(frozen=True)
class GazeboAirframe:
    """Marker for :class:`geneticwing.closedloop.LoopConfig.sixdof`: fly with :class:`GazeboPlant`."""

    substep: float = 0.01  # s, RK4 step of the physics and period of the autopilot

    def make_plant(self, gains: AutopilotGains | None = None) -> GazeboPlant:
        """A plant of one aircraft, what the closed loop flies."""
        return GazeboPlant(1, gains or AutopilotGains(), self.substep)

    def point_mass(self) -> Aircraft:
        """The point-mass aircraft to plan with (situations flown by this plant must use it)."""
        return advanced_plane_platform().aircraft


@lru_cache(maxsize=1)
def advanced_plane_platform() -> Platform:
    """The Advanced Plane as a :class:`~geneticwing.benchmarks.Platform`: the planners' point mass (mass, area and
    polar of the SDF, C_L max of the trimmed aircraft), its propeller's static thrust (motor constant times the
    maximum rotor speed squared, 21.9 N), situations starting at 10 m/s and limited to 20 m/s (PX4's default
    FW_AIRSPD_MIN and FW_AIRSPD_MAX; best L/D is at 8.0 m/s, too close to the stall margin, 7.8 m/s at 0.9 C_L max)."""
    from geneticwing.benchmarks import Platform

    p = gz.ADVANCED_PLANE
    return Platform(
        "advanced_plane",
        gazebo_airframe().point_mass(),
        float(p["motor_constant"] * p["omega_max"] ** 2),
        cruise_airspeed=10.0,
        airspeed_max=20.0,
    )


# our da (rolls right) and dr (yaws right) are the opposite of gzplane's
_TO_GZ = np.array([1.0, -1.0, -1.0])


def _enu_to_ned(v: ArrayLike) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.stack([v[..., 1], v[..., 0], -v[..., 2]], axis=-1)


_ned_to_enu = _enu_to_ned


class GazeboPlant:
    """``n`` Advanced Planes flown by their autopilots, stepped by the path tracker of :mod:`geneticwing.simulation`.

    ``params`` replaces the physics' parameters (:data:`geneticwing.gzplane.ADVANCED_PLANE`); the autopilot's model
    ``af`` stays :func:`gazebo_airframe`. ``Y`` is the state ``(n, 16)`` of :mod:`geneticwing.gzplane`.

    With ``n = 1`` positions, velocities and accelerations are ``(3,)`` and commands scalars, as for
    :class:`~geneticwing.sixdof.SixDofPlant`; with ``n > 1`` they are ``(n, 3)`` and ``(n,)`` (a scalar command goes
    to every aircraft).

    ``log`` has the names, units, signs and clock of :class:`~geneticwing.sixdof.SixDofPlant`'s: one sample per
    tracker step, taken at the start of the step, ``t`` being the time passed to :meth:`step`. Each sample is an
    array ``(n,)`` (``n = 1`` included), ``da`` and ``dr`` are turned to that module's signs, and ``thrust`` is what
    the rotor gives (its lag included), not the command.
    """

    def __init__(
        self,
        n: int = 1,
        gains: AutopilotGains = AutopilotGains(),  # noqa: B008 (a frozen dataclass: sharing it is safe)
        substep: float = 0.01,
        params: dict | None = None,
    ) -> None:
        self.n, self.gains, self.substep = n, gains, substep
        self.sim = gz.AdvancedPlane(n, params)
        self.af = af = gazebo_airframe()
        self.Y: np.ndarray | None = None
        self.integral = np.zeros((n, 2))  # of the C_L error (in C_L) and of the bank error (rad s), as SixDofPlant
        a = np.linspace(0.0, af.alpha_cl_max, 2001)
        cl_static = af.static_cl(a)
        protected = float(
            a[np.searchsorted(cl_static, gains.cl_protect_fraction * float(af.static_cl(af.alpha_cl_max)))]
        )
        self.alpha_limit = min(protected, af.alpha_cl_max - gains.alpha_margin)
        self.log: dict[str, list] = {
            k: []
            for k in (
                "t",
                "alpha",
                "beta",
                "phi",
                "p",
                "q",
                "r",
                "de",
                "da",
                "dr",
                "thrust",
                "saturated",
                "cl_cmd",
                "cl",
            )
        }
        self._before = None

    # -- shapes ---------------------------------------------------------------------------------
    def _vec(self, x: ArrayLike, width: int | None = None) -> np.ndarray:
        """``x`` given to every aircraft: ``(n,)``, or ``(n, width)``."""
        x = np.asarray(x, dtype=float)
        return np.broadcast_to(x, (self.n,) if width is None else (self.n, width)).copy()

    def _out(self, x: np.ndarray) -> np.ndarray:
        """``x`` without its batch axis when there is one aircraft."""
        return x[0] if self.n == 1 else x

    # -- wind -----------------------------------------------------------------------------------
    def _wind_ned(self, wind: WindField, Y: np.ndarray, t: float) -> np.ndarray:
        """Wind (NED, m/s) at every aircraft's centre of gravity, ``(n, 3)``."""
        p_enu = np.stack([Y[:, gz.YE], Y[:, gz.XN], Y[:, gz.H]], axis=-1)
        return _enu_to_ned(np.reshape(wind(p_enu, t), (self.n, 3)))

    @staticmethod
    def _to_body(Y: np.ndarray, v_ned: np.ndarray) -> np.ndarray:
        """NED vectors ``(n, 3)`` in each aircraft's body axes (FRD)."""
        C = gz.dcm_body_to_ned(Y[:, gz.PHI], Y[:, gz.TH], Y[:, gz.PSI])
        return np.einsum("nji,nj->ni", C, v_ned)

    # -- autopilot model (vectorized sixdof.pitch_terms and SixDofPlant._alpha_for_cl) --------------------------------
    def _pitch_terms(self, alpha: ArrayLike, q_hat: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        af = self.af
        k = af.cp[0] / af.mac
        a = (
            af.Cem0
            + af.Cema * alpha
            + af.Cemq * q_hat
            + k * (np.cos(alpha) * (af.CL0 + af.CLa * alpha + af.CLq * q_hat) + np.sin(alpha) * af.CD0)
        )
        b = af.Cemde + k * np.cos(alpha) * af.CLde
        return a, b

    def _elevator_feedforward(self, alpha: ArrayLike, q_hat: ArrayLike) -> np.ndarray:
        a, b = self._pitch_terms(alpha, q_hat)
        return -a / b

    def _alpha_for_cl(self, cl: ArrayLike, q_hat: ArrayLike) -> np.ndarray:
        af = self.af

        def total(alpha):
            return af.CL0 + af.CLa * alpha + af.CLq * q_hat + af.CLde * self._elevator_feedforward(alpha, q_hat)

        a0 = (cl - af.CL0) / af.CLa
        slope = (total(a0 + 0.01) - total(a0)) / 0.01
        return a0 + (cl - total(a0)) / slope

    # -- start ----------------------------------------------------------------------------------
    def begin(
        self, p_enu: ArrayLike, v_enu: ArrayLike, wind: WindField, t: float, cl: ArrayLike, bank: ArrayLike
    ) -> None:
        """Start from point-mass states (first segment), or carry on if already flying from there.

        As :meth:`geneticwing.sixdof.SixDofPlant.begin`; the rotor starts at its minimum speed."""
        p_ned = _enu_to_ned(self._vec(p_enu, 3))
        if self.Y is not None:
            here = np.stack([self.Y[:, gz.XN], self.Y[:, gz.YE], -self.Y[:, gz.H]], axis=-1)
            if np.all(np.linalg.norm(here - p_ned, axis=-1) < 1e-6):
                return
        af = self.af
        cl, bank = self._vec(cl), self._vec(bank)
        w_ned = _enu_to_ned(np.reshape(wind(np.reshape(_ned_to_enu(p_ned), (self.n, 3)), t), (self.n, 3)))
        v_ned = _enu_to_ned(self._vec(v_enu, 3))
        v_air = v_ned - w_ned
        speed = np.linalg.norm(v_air, axis=-1)
        psi = np.arctan2(v_air[:, 1], v_air[:, 0])
        gamma = np.arcsin(np.clip(-v_air[:, 2] / speed, -1.0, 1.0))
        alpha = self._alpha_for_cl(cl, 0.0)
        theta = gamma + alpha * np.cos(bank)
        Y = np.zeros((self.n, gz.N_STATE))
        Y[:, gz.XN], Y[:, gz.YE], Y[:, gz.H] = p_ned[:, 0], p_ned[:, 1], -p_ned[:, 2]
        Y[:, gz.PHI], Y[:, gz.TH], Y[:, gz.PSI] = bank, theta, psi
        Y[:, gz.U : gz.W + 1] = self._to_body(Y, v_ned)  # ground velocity in body axes
        omega = af.g * np.tan(bank) / np.maximum(speed, 1.0)  # coordinated turn rate
        Y[:, gz.P] = -omega * np.sin(theta)
        Y[:, gz.Q] = omega * np.sin(bank) * np.cos(theta)
        Y[:, gz.R] = omega * np.cos(bank) * np.cos(theta)
        Y[:, gz.DE] = self._elevator_feedforward(alpha, Y[:, gz.Q] * af.mac / (2 * speed))
        Y[:, gz.OM] = self.sim.p["omega_min"]
        self.Y = Y
        self.integral[:] = 0.0

    # -- autopilot ------------------------------------------------------------------------------
    def _surface_commands(
        self, Y: np.ndarray, F: dict[str, np.ndarray], cl_cmd: np.ndarray, bank_cmd: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized SixDofPlant._surface_commands; returns gzplane commands [de, da, dr] and saturation flags."""
        af, k = self.af, self.gains
        alpha, beta = F["alpha_cp"], F["beta_cp"]
        speed = np.maximum(F["V_ld"], 3.0)
        qbar = np.maximum(F["qbar"], 1.0)
        phi, theta = Y[:, gz.PHI], Y[:, gz.TH]
        p, q, r = Y[:, gz.P], Y[:, gz.Q], Y[:, gz.R]
        omega = af.g * np.tan(phi) / speed
        qs = qbar * af.area
        cl_cmd = np.maximum(cl_cmd, k.n_min * af.weight / qs)
        cl_cmd = np.where(theta < -k.pitch_down_max, np.maximum(cl_cmd, k.n_pull_up * af.weight / qs), cl_cmd)
        bank_cmd = np.clip(bank_cmd, -k.bank_max, k.bank_max)
        # pitch: the lift coefficient the accelerometer and the air data measure (aerodynamic force only)
        force = F["F_aero"]
        sa, ca = np.sin(alpha), np.cos(alpha)
        cl_meas = (force[:, 0] * sa - force[:, 2] * ca) / qs
        self._cl = (cl_cmd, cl_meas)
        q_ff = (qs * cl_cmd / af.mass - af.g * np.cos(theta) * np.cos(phi)) / speed
        q_hat_ff = q_ff * af.mac / (2 * speed)
        alpha_trim = self._alpha_for_cl(cl_cmd, q_hat_ff)
        alpha_free = alpha_trim + self.integral[:, 0] / af.CLa
        update = ~((alpha_free >= self.alpha_limit) & (cl_cmd > cl_meas))  # anti-windup at the alpha protection
        self.integral[:, 0] = np.where(
            update, np.clip(self.integral[:, 0] + k.k_cl_i * (cl_cmd - cl_meas) * dt, -0.3, 0.3), self.integral[:, 0]
        )
        alpha_cmd = np.minimum(alpha_trim + self.integral[:, 0] / af.CLa, self.alpha_limit)
        q_cmd = q_ff + k.k_alpha * (alpha_cmd - alpha)
        q_cmd = np.where(
            alpha > self.alpha_limit, np.minimum(q_cmd, 2.0 * k.k_alpha * (self.alpha_limit - alpha)), q_cmd
        )
        _, control_power = self._pitch_terms(alpha_cmd, q_hat_ff)
        de = self._elevator_feedforward(alpha_cmd, q_hat_ff) + af.jy * k.k_q * (q_cmd - q) / (
            qs * af.mac * control_power
        )
        # roll
        err_phi = bank_cmd - phi
        self.integral[:, 1] = np.clip(self.integral[:, 1] + err_phi * dt, -0.2, 0.2)
        p_cmd = np.clip(k.k_phi * err_phi + k.k_phi_i * self.integral[:, 1], -k.roll_rate_max, k.roll_rate_max)
        p_cmd = p_cmd - omega * np.sin(theta)
        to_hat = af.span / (2.0 * speed)
        da = -af.Cellp * p_cmd * to_hat / af.Cellda + af.jx * k.k_p * (p_cmd - p) / (qs * af.span * af.Cellda)
        # yaw: coordinated-turn yaw rate and zero sideslip
        r_cmd = omega * np.cos(phi) * np.cos(theta)
        dr = (-af.Cenr * r_cmd * to_hat - af.Cenp * p * to_hat - af.Cenda * da) / af.Cendr + af.jz * (
            k.k_r * (r_cmd - r) + k.k_beta * beta
        ) / (qs * af.span * af.Cendr)
        cmd = np.stack([de, da, dr], axis=-1)
        lim = np.asarray(af.deflection_max)
        return np.clip(cmd, -lim, lim) * _TO_GZ, np.any(np.abs(cmd) > lim, axis=-1)

    # -- one tracker step ---------------------------------------------------------------------------
    def step(
        self, wind: WindField, t: float, dt: float, cl_cmd: ArrayLike, bank_cmd: ArrayLike, thrust: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fly ``dt`` seconds from ``t`` with the commands held (``bank_cmd`` in rad, ``thrust`` in N).

        Returns the new positions and velocities, and the accelerations at the START of the step, all ENU and
        ground-relative."""
        n_sub = max(1, int(round(dt / self.substep)))
        h = dt / n_sub
        cl_cmd, bank_cmd, thrust = self._vec(cl_cmd), self._vec(bank_cmd), self._vec(thrust)
        thr = self.sim.throttle_for_thrust(thrust)
        sim, zero = self.sim, np.zeros((self.n, 3))
        self._before = (self.Y.copy(), self.integral.copy())
        acc0 = None

        def rates(Y, cmd, time, forces=None):
            if forces is None:  # the wind at this RK4 stage's position, in this stage's body axes
                forces = sim.forces(Y, self._to_body(Y, self._wind_ned(wind, Y, time)))
            return sim.derivatives(Y, cmd, thr, None, zero, forces=forces)

        for i in range(n_sub):
            ti = t + i * h
            Y = self.Y
            F = sim.forces(Y, self._to_body(Y, self._wind_ned(wind, Y, ti)))
            cmd, saturated = self._surface_commands(Y, F, cl_cmd, bank_cmd, h)
            cmd = np.clip(cmd, sim.act_min, sim.act_max)
            k1, a1 = rates(Y, cmd, ti, F)
            k2, _ = rates(Y + 0.5 * h * k1, cmd, ti + 0.5 * h)
            k3, _ = rates(Y + 0.5 * h * k2, cmd, ti + 0.5 * h)
            k4, _ = rates(Y + h * k3, cmd, ti + h)
            self.Y = sim.post_step(Y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4))
            if i == 0:
                acc0 = a1
                for key, val in (
                    ("t", np.full(self.n, ti)),
                    ("alpha", F["alpha_cp"]),
                    ("beta", F["beta_cp"]),
                    ("phi", Y[:, gz.PHI]),
                    ("p", Y[:, gz.P]),
                    ("q", Y[:, gz.Q]),
                    ("r", Y[:, gz.R]),
                    ("de", Y[:, gz.DE]),
                    ("da", -Y[:, gz.DA]),
                    ("dr", -Y[:, gz.DR]),
                    ("thrust", F["T"]),
                    ("saturated", saturated),
                    ("cl_cmd", self._cl[0]),
                    ("cl", self._cl[1]),
                ):
                    self.log[key].append(np.array(val, dtype=float))
        return self._out(self.position_enu()), self._out(self.velocity_enu()), self._out(_ned_to_enu(acc0))

    def undo_step(self) -> None:
        """Take back the last :meth:`step` (see :meth:`geneticwing.sixdof.SixDofPlant.undo_step`)."""
        self.Y, self.integral = self._before
        for v in self.log.values():
            v.pop()

    def position_enu(self) -> np.ndarray:
        """Positions of the centres of gravity ``(n, 3)``, m (batched even with one aircraft)."""
        return np.stack([self.Y[:, gz.YE], self.Y[:, gz.XN], self.Y[:, gz.H]], axis=-1)

    def velocity_enu(self) -> np.ndarray:
        """Velocities relative to the ground ``(n, 3)``, m/s (batched even with one aircraft)."""
        C = gz.dcm_body_to_ned(self.Y[:, gz.PHI], self.Y[:, gz.TH], self.Y[:, gz.PSI])
        return _ned_to_enu(np.einsum("nij,nj->ni", C, self.Y[:, gz.U : gz.W + 1]))

    def summary(self) -> dict[str, float] | list[dict[str, float]]:
        """Per aircraft: extreme angle of attack, sideslip, roll rate and surfaces, fraction of saturated steps.

        The keys of :meth:`geneticwing.sixdof.SixDofPlant.summary`; one dict, or a list of ``n`` when ``n > 1``."""
        lg = {k: np.asarray(v, dtype=float) for k, v in self.log.items()}  # (steps, n)
        if lg["t"].size == 0:
            return {} if self.n == 1 else [{} for _ in range(self.n)]
        rows = [
            dict(
                alpha_max_deg=float(np.degrees(lg["alpha"][:, j].max())),
                beta_max_deg=float(np.degrees(np.abs(lg["beta"][:, j]).max())),
                roll_rate_max_dps=float(np.degrees(np.abs(lg["p"][:, j]).max())),
                aileron_max_deg=float(np.degrees(np.abs(lg["da"][:, j]).max())),
                elevator_max_deg=float(np.degrees(np.abs(lg["de"][:, j]).max())),
                rudder_max_deg=float(np.degrees(np.abs(lg["dr"][:, j]).max())),
                saturated_fraction=float(lg["saturated"][:, j].mean()),
            )
            for j in range(self.n)
        ]
        return rows[0] if self.n == 1 else rows
