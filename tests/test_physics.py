"""Point-mass simulators: polar sink, energy balance, NumPy against PyTorch, bounded commands."""

import numpy as np
import pytest
import torch

from geneticwing.aircraft import SBXC_APPROX as AC
from geneticwing.benchmarks import (
    canonical_scenario,
    heading_context_raw,
    heading_frame_context,
    s1_family,
    weather_family,
)
from geneticwing.flatness import flat_state
from geneticwing.physvae import from_unit_commands, mirror_commands, to_unit_commands
from geneticwing.soaring import SoaringProblem
from geneticwing.torchsim import CanonicalWorld, SimConfig, commands_from_raw, simulate, simulate_flights

# A situation whose thermal is 3 km away: the air where we fly is still.
STILL = (np.array([3000.0, 0.0, 300.0, 1.2, 0.0, 0.0]) - [0, 0, 250, 2, 0, 0]) / [200, 200, 70, 0.8, 4, 4]


def test_steady_glide_turn_loses_exactly_the_polar_sink_even_with_large_steps():
    airspeed, bank = 9.0, np.radians(30.0)
    _, sink, cl = AC.steady_glide(airspeed, bank)
    cfg = SimConfig(AC, dt=0.4, knots=61, initial_airspeed=airspeed)
    t, p, v, _ = simulate_flights(np.tile([cl, bank, 0.0], (1, 61, 1)), STILL, cfg)
    energy = p[0, :, 2] + np.sum(v[0] ** 2, axis=-1) / (2 * AC.g)
    q = len(t) // 4  # skip the transient from the level-flight start
    rate = (energy[-1] - energy[q]) / (t[-1] - t[q])
    assert abs(rate + sink) < 2e-3


def test_numpy_and_torch_simulators_agree():
    cfg = SimConfig(AC, dt=0.4, knots=31)
    ctx = heading_frame_context(s1_family(2)[0])
    # Smooth flight: the float32 (torch) and float64 (NumPy) runs agree over the whole horizon.
    _, _, cl = AC.steady_glide(9.0, np.radians(20.0))
    smooth = np.tile([cl, np.radians(20.0), 2.0], (2, cfg.knots, 1))
    _, pt, _, _ = simulate(torch.tensor(smooth, dtype=torch.float32), np.tile(ctx, (2, 1)), cfg)
    _, pn, _, _ = simulate_flights(smooth, ctx, cfg)
    np.testing.assert_allclose(pt.numpy(), pn, atol=0.05)
    # Random, aggressive commands are chaotic: rounding differences grow, so compare the first 15 s.
    cmds = commands_from_raw(torch.randn(3, cfg.knots, 3, generator=torch.Generator().manual_seed(0)), cfg)
    _, pt, _, _ = simulate(cmds, np.tile(ctx, (3, 1)), cfg)
    _, pn, _, _ = simulate_flights(cmds.numpy(), ctx, cfg)
    early = int(15.0 / cfg.dt)
    np.testing.assert_allclose(pt.numpy()[:, :early], pn[:, :early], atol=0.05)


def test_any_bounded_commands_respect_the_dynamic_constraints():
    cfg = SimConfig(AC, dt=0.4, knots=31)
    ctx = heading_frame_context(s1_family(4)[0])
    problem = SoaringProblem(canonical_scenario(ctx))
    raw = 3.0 * torch.randn(32, cfg.knots, 3, generator=torch.Generator().manual_seed(1))
    t, p, v, a = simulate_flights(commands_from_raw(raw, cfg).numpy(), ctx, cfg)
    tt = np.broadcast_to(t, p.shape[:-1])
    hinges = problem.hinges(flat_state(AC, tt, p, v, a, problem.scenario.wind(p, tt)))
    for name in ("cl", "bank", "load", "thrust_max", "brake"):
        assert hinges[name].max() <= 1e-6, name


def test_unit_commands_round_trip_and_mirror():
    cfg = SimConfig(AC, knots=5)
    rng = np.random.default_rng(0)
    u = rng.uniform(size=(4, 15))
    np.testing.assert_allclose(to_unit_commands(from_unit_commands(u, cfg), cfg), u)
    ctx = rng.normal(size=(4, 6))
    mc, mu = mirror_commands(ctx, u)
    np.testing.assert_allclose(from_unit_commands(mu, cfg)[..., 1], -from_unit_commands(u, cfg)[..., 1])
    np.testing.assert_allclose(mc[:, [1, 5]], -ctx[:, [1, 5]])
    np.testing.assert_allclose(mc[:, [0, 2, 3, 4]], ctx[:, [0, 2, 3, 4]])


@pytest.mark.parametrize("family", ["s1", "weather"])
def test_torch_wind_is_the_scenarios_wind(family):
    """The PyTorch simulator has its own thermals (Gaussian, and Allen's with the sink between thermals): in the
    core, in the ring around it, far out and above the layer they are the ones the scorer uses."""
    if family == "s1":
        contexts = np.array([heading_frame_context(s1_family(i)[0]) for i in range(6)])
    else:
        contexts = np.array([weather_family(i)[1] for i in range(6)])
    raw = heading_context_raw(contexts)
    depth = raw[:, 6] if family == "weather" else np.full(6, 1000.0)
    world = CanonicalWorld(contexts, SimConfig(AC))
    rng = np.random.default_rng(0)
    updrafts = []
    for t in (0.0, 35.0):
        core = raw[:, :2] + t * raw[:, 4:6]
        for _ in range(60):  # up to 600 m from the core, and up to 1.2 times the layer's depth
            distance, angle = rng.uniform(0.0, 600.0, 6), rng.uniform(0.0, 2.0 * np.pi, 6)
            offset = distance[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=-1)
            p = np.column_stack([core + offset, rng.uniform(0.02, 1.2, 6) * depth])
            expected = np.array([canonical_scenario(c).wind(x, t) for c, x in zip(contexts, p)])
            np.testing.assert_allclose(world(torch.tensor(p, dtype=torch.float32), t).numpy(), expected, atol=2e-3)
            updrafts.append(expected[:, 2])
    assert np.max(updrafts) > 1.0 and np.sum(np.array(updrafts) == 0.0) > 50  # in the core, and above the layer
    assert family == "s1" or np.min(updrafts) < -0.1  # and in the sinking air


def test_energy_gained_is_the_motors_work_less_the_drags():
    """In still air the energy stored (the scorer's end points) is the work of thrust less that of the polar's drag
    along the flight; a uniform wind brings nothing and changes no score."""
    cfg = SimConfig(AC, horizon=30.0, dt=0.2, knots=31)
    s = np.linspace(0.0, 1.0, cfg.knots)
    commands = np.stack(
        [
            np.stack([0.6 + 0.2 * np.sin(5 * s), 0.6 * np.sin(8 * s), 6.0 * s], axis=-1),
            np.stack([0.7 + 0.0 * s, np.radians(30.0) + 0.0 * s, 4.0 + 0.0 * s], axis=-1),
            np.stack([0.5 + 0.1 * s, -0.5 * s, 0.0 * s], axis=-1),  # a glide
        ]
    )
    windy = STILL + np.array([0.0, 0.0, 0.0, 0.0, 3.0, -2.0]) / [200, 200, 70, 0.8, 4, 4]
    evaluations = []
    for context in (STILL, windy):
        t, p, v, a = simulate_flights(commands, context, cfg)
        problem = SoaringProblem(canonical_scenario(context))
        tt = np.broadcast_to(t, p.shape[:-1])
        state = flat_state(AC, tt, p, v, a, problem.scenario.wind(p, tt))
        ev = problem.score(state)
        efficiency = problem.scenario.efficiency
        drag = AC.dynamic_pressure(state.airspeed) * AC.wing_area * AC.drag_coefficient(state.cl)
        drag_work = np.trapezoid(drag * state.airspeed, t, axis=-1)
        np.testing.assert_allclose(ev.stored_energy, efficiency * ev.propulsive_energy - drag_work, rtol=2e-3)
        np.testing.assert_allclose(ev.net_energy, ev.propulsive_energy - ev.stored_energy / efficiency)
        evaluations.append(ev)
    np.testing.assert_allclose(evaluations[1].cost, evaluations[0].cost, rtol=1e-6)
    assert evaluations[0].propulsive_energy[2] < 1e-6 < evaluations[0].propulsive_energy[1]
