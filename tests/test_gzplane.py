"""The batched Gazebo model of the Advanced Plane against the 6-DOF port, and the checks that aircraft match."""

import numpy as np
import pytest

from geneticwing import gzplane as gz
from geneticwing.gzplant import GazeboPlant, gazebo_airframe
from geneticwing.sixdof import PHI, PSI, THETA, P, SixDofPlant, U, W, advanced_plane, aero_wrench, rotation
from geneticwing.wind.base import UniformWind


def _random_states(n, rng):
    Y = np.zeros((n, gz.N_STATE))
    Y[:, gz.U] = rng.uniform(5.0, 20.0, n)
    Y[:, gz.V] = rng.uniform(-3.0, 3.0, n)
    Y[:, gz.W] = rng.uniform(-3.0, 8.0, n)  # up to past the stall
    Y[:, gz.P : gz.R + 1] = rng.uniform(-1.0, 1.0, (n, 3))
    Y[:, gz.PHI] = rng.uniform(-0.8, 0.8, n)
    Y[:, gz.TH] = rng.uniform(-0.4, 0.4, n)
    Y[:, gz.PSI] = rng.uniform(-3.0, 3.0, n)
    Y[:, gz.H] = 300.0
    Y[:, gz.DE : gz.DR + 1] = rng.uniform(-0.6, 0.6, (n, 3))
    wind = rng.uniform(-3.0, 3.0, (n, 3))
    return Y, wind


def test_aerodynamics_match_the_sixdof_port():
    """Same AdvancedLiftDrag as geneticwing.sixdof.advanced_plane: forces and moments, stall included."""
    rng = np.random.default_rng(0)
    Y, wind_ned = _random_states(200, rng)
    sim = gz.AdvancedPlane(len(Y))
    C = gz.dcm_body_to_ned(Y[:, gz.PHI], Y[:, gz.TH], Y[:, gz.PSI])
    F = sim.forces(Y, np.einsum("nji,nj->ni", C, wind_ned))
    af = advanced_plane()
    for i in range(len(Y)):
        x = np.zeros(12)
        x[U : W + 1] = Y[i, gz.U : gz.W + 1]
        x[P : P + 3] = Y[i, gz.P : gz.R + 1]
        x[PHI], x[THETA], x[PSI] = Y[i, gz.PHI], Y[i, gz.TH], Y[i, gz.PSI]
        surfaces = Y[i, gz.DE : gz.DR + 1] * np.array([1.0, -1.0, -1.0])  # da, dr: opposite conventions
        np.testing.assert_allclose(rotation(*x[PHI : PSI + 1]), C[i], atol=1e-12)
        force, moment, _ = aero_wrench(af, x, surfaces, wind_ned[i])
        np.testing.assert_allclose(F["F_aero"][i], force, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(F["M_aero"][i], moment, rtol=1e-9, atol=1e-9)


def test_trim_matches_the_sixdof_port():
    """Trimmed straight flight at 10 m/s: same elevator as the port's glide trim, for the same aircraft."""
    sim = gz.AdvancedPlane(1)
    _, controls, _, ok = sim.trim(10.0)
    assert ok[0]
    assert -0.20 < controls[0, 0] < -0.10  # nose-up elevator of about -9 deg (the 0.12 m centre of pressure)


@pytest.mark.parametrize("n", [1, 3])
def test_plant_flies_like_the_sixdof_port(n):
    """Same autopilot, same aerodynamics: the batched Gazebo plant follows the port's flight of the same aircraft
    (only the propeller and Gazebo's servos differ), every aircraft of a batch alike."""
    wind = UniformWind((1.0, -0.5, 0.0))
    cl, bank = 0.55, np.radians(30.0)
    p0, v0 = np.array([0.0, 0.0, 300.0]), np.array([0.0, 11.0, 0.0])
    port = SixDofPlant(gazebo_airframe())
    port.begin(p0, v0, wind, 0.0, cl, 0.0)
    plant = GazeboPlant(n)
    plant.begin(np.tile(p0, (n, 1)) if n > 1 else p0, np.tile(v0, (n, 1)) if n > 1 else v0, wind, 0.0, cl, 0.0)
    for k in range(200):  # 4 s: a roll into a 30 deg turn
        p_port, _, _ = port.step(wind, 0.02 * k, 0.02, cl, bank, 3.0)
        p, _, _ = plant.step(wind, 0.02 * k, 0.02, cl, bank, 3.0)
    phi_port, phi = np.asarray(port.log["phi"]), np.asarray(plant.log["phi"]).reshape(200, n)
    cl_port, cl_gz = np.asarray(port.log["cl"]), np.asarray(plant.log["cl"]).reshape(200, n)
    assert np.max(np.abs(phi - phi_port[:, None])) < np.radians(1.0)
    assert np.max(np.abs(cl_gz - cl_port[:, None])) < 0.02
    assert np.max(np.linalg.norm(np.reshape(p, (n, 3)) - p_port, axis=-1)) < 0.5  # m, after 4 s and 45 m
    if n > 1:
        np.testing.assert_allclose(p, np.broadcast_to(p[0], p.shape), atol=1e-9)


def test_undo_step_restores_the_state():
    plant = GazeboPlant(1)
    wind = UniformWind((1.0, 0.0, 0.0))
    plant.begin(np.array([0.0, 0.0, 300.0]), np.array([0.0, 11.0, 0.0]), wind, 0.0, 0.5, 0.0)
    plant.step(wind, 0.0, 0.02, 0.5, 0.2, 2.0)
    Y = plant.Y.copy()
    plant.step(wind, 0.02, 0.02, 0.5, 0.2, 2.0)
    plant.undo_step()
    np.testing.assert_array_equal(plant.Y, Y)
    assert len(plant.log["t"]) == 1


def test_closed_loop_refuses_a_plant_that_is_not_the_situations_aircraft():
    """The tracker computes C_L and thrust for the situation's aircraft: flying the 1 kg Gazebo plane on an SB-XC
    situation would be meaningless, so the closed loop refuses it before planning."""
    from geneticwing.benchmarks import weather_family
    from geneticwing.closedloop import LoopConfig, fly_closed_loop
    from geneticwing.gzplant import GazeboAirframe

    situation, _ = weather_family(600)
    with pytest.raises(ValueError, match="not the situation's aircraft"):
        fly_closed_loop(situation, situation.wind, None, None, LoopConfig(sixdof=GazeboAirframe()))


def test_advanced_plane_platform_flows_through_the_families():
    """The weather family flown with the Advanced Plane: its point mass, its propeller's thrust, its speeds;
    the canonical frame (what the planners plan in) keeps them, and the SB-XC defaults are unchanged."""
    from geneticwing.benchmarks import SBXC, canonical_scenario, platform, platform_for, weather_family

    ap = platform("advanced_plane")
    assert ap.aircraft == gazebo_airframe().point_mass()
    assert ap.thrust_max == pytest.approx(gz.ADVANCED_PLANE["motor_constant"] * gz.ADVANCED_PLANE["omega_max"] ** 2)
    assert ap.strip_wing is None and platform_for(ap.aircraft) is ap
    situation, context = weather_family(600, ap)
    canonical = canonical_scenario(context, ap)
    for sc in (situation, canonical):
        assert (sc.aircraft, sc.thrust_max, sc.airspeed, sc.airspeed_max) == (ap.aircraft, ap.thrust_max, 10.0, 20.0)
    sbxc, _ = weather_family(600)
    assert (sbxc.aircraft, sbxc.thrust_max, sbxc.airspeed, sbxc.airspeed_max) == (SBXC.aircraft, 15.0, 9.0, 25.0)
    np.testing.assert_array_equal(context, weather_family(600)[1])  # same air, same context


def test_command_planner_refuses_a_vae_trained_for_another_aircraft():
    from geneticwing.benchmarks import SBXC, platform, weather_family
    from geneticwing.closedloop import LatentPlanner

    situation, _ = weather_family(600, platform("advanced_plane"))
    planner = LatentPlanner(vae=None, cfg=SBXC.sim_config(True, dt=0.4, knots=61))
    with pytest.raises(ValueError, match="trained for"):
        planner._problem(situation)


def test_a_flight_that_diverges_is_lost():
    """A NaN state compares false with every limit: the closed loop must mark it lost, not feasible."""
    from geneticwing.benchmarks import platform, weather_family
    from geneticwing.closedloop import LoopConfig, Plan, exact_belief, fly_closed_loop

    situation, _ = weather_family(600, platform("advanced_plane"))

    def broken(scenario, rng, start=None):
        from geneticwing.flatness import flat_state

        t = np.linspace(0.0, 10.0, 51)
        p = np.zeros((51, 3)) + np.array(scenario.start)
        v = np.tile([0.0, scenario.airspeed, 0.0], (51, 1))
        p = p + t[:, None] * v
        v[25:] = np.nan
        return Plan(flat_state(scenario.aircraft, t, p, v, np.zeros_like(v), scenario.wind(p, t)), 0.0, True)

    flight = fly_closed_loop(
        situation, situation.wind, exact_belief(situation), broken, LoopConfig(duration=8.0, replan_every=None)
    )
    assert "diverged" in flight.violated and not flight.feasible


def test_sixdof_flights_are_judged_on_the_airframes_angle_of_attack():
    """The point mass stalls at its trimmed C_L max; the 6-DOF wing at its lift curve's maximum. A 6-DOF flight
    at C_L 0.84 but 10 deg of angle of attack keeps its margin; at 12 deg it eats it; past 15.5 deg it stalls."""
    from dataclasses import replace
    from types import SimpleNamespace

    from geneticwing.benchmarks import platform, weather_family
    from geneticwing.closedloop import FLIGHT_TOLERANCE, airframe_envelope
    from geneticwing.flatness import flat_state
    from geneticwing.soaring import SoaringProblem

    situation, _ = weather_family(600, platform("advanced_plane"))
    problem = SoaringProblem(situation)
    t = np.linspace(0.0, 1.0, 3)
    p = np.array(situation.start) + t[:, None] * np.array([0.0, 8.0, 0.0])
    v = np.tile([0.0, 8.0, 0.0], (3, 1))
    state = flat_state(
        situation.aircraft, t[None], p[None], v[None], np.zeros_like(v)[None], situation.wind(p, t)[None]
    )
    state = replace(state, cl=np.full((1, 3), 0.84))  # beyond 0.9 C_L max of the point mass
    assert np.max(problem.hinges(state)["cl"]) > FLIGHT_TOLERANCE
    af = gazebo_airframe()
    bank_max = np.radians(situation.bank_max_deg)

    def judge(alpha_deg, phi):
        plant = SimpleNamespace(af=af, log={"alpha": [np.radians(alpha_deg)] * 2, "phi": [phi] * 2})
        hinges, stalled, angles = airframe_envelope(plant, problem, state, problem.hinges(state))
        return np.max(hinges["cl"]), np.max(hinges["bank"]), stalled, angles

    cl, bank, stalled, angles = judge(10.0, 0.5 * bank_max)
    assert cl <= 0.0 and bank <= 0.0 and not stalled
    assert angles["alpha_margin_deg"] == pytest.approx(11.4, abs=0.2)
    assert angles["alpha_stall_deg"] == pytest.approx(np.degrees(af.alpha_cl_max))
    cl, bank, stalled, _ = judge(12.0, 1.1 * bank_max)
    assert cl > FLIGHT_TOLERANCE and bank > FLIGHT_TOLERANCE and not stalled
    assert judge(16.0, 0.0)[2]
