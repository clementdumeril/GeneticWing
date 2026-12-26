"""GeneticWing: evolutionary, flatness-based planning of energy-harvesting
trajectories for fixed-wing UAVs.

Conventions used throughout the package:

* Inertial frame is ENU (x east, y north, z up), SI units.
* Wind ``W(p, t)`` is the velocity of the air mass in that frame, so a
  positive ``W[..., 2]`` is rising air.
* Arrays carry time along the second-to-last axis and space along the last
  one, ``(..., N, 3)``, so a whole population can be evaluated at once.

Main modules, in the order the pipeline uses them:

* Planning core: :mod:`~geneticwing.bernstein` and :mod:`~geneticwing.spline`
  (position curves), :mod:`~geneticwing.flatness` (airspeed, C_L, bank and
  thrust from a curve), :mod:`~geneticwing.energy` (netto variometer),
  :mod:`~geneticwing.aircraft` (drag polars), :mod:`~geneticwing.strip`
  (span-resolved turn limits), :mod:`~geneticwing.wind` (wind fields).
* Problems: :mod:`~geneticwing.soaring` (genome, energy cost, constraints) and
  :mod:`~geneticwing.benchmarks` (scenarios, randomized families, platforms).
* Planners without learning: :mod:`~geneticwing.evolution` (genetic algorithms,
  CMA-ES), :mod:`~geneticwing.planning` (local NLP),
  :mod:`~geneticwing.policies` (reactive law tuned offline),
  :mod:`~geneticwing.nmpc` (nonlinear MPC; needs PyTorch and CasADi).
* Learned planners, which need PyTorch: :mod:`~geneticwing.student` (flow
  matching), :mod:`~geneticwing.latent` (search in a VAE's latent space),
  :mod:`~geneticwing.physvae` (VAE over commands) and its simulator
  :mod:`~geneticwing.torchsim`.
* Flight: :mod:`~geneticwing.simulation` (point mass),
  :mod:`~geneticwing.sixdof` (rigid body), :mod:`~geneticwing.gzplane` and
  :mod:`~geneticwing.gzplant` (PX4's Advanced Plane as Gazebo flies it),
  :mod:`~geneticwing.closedloop` (replanning in flight).
* Cross-country: :mod:`~geneticwing.crosscountry` (known thermals),
  :mod:`~geneticwing.blind` (variometer only), :mod:`~geneticwing.weather`
  (thermals from a weather forecast).

Importing the package loads NumPy only; import the modules above by name.
"""

from geneticwing.aircraft import STRATOSURFER_APPROX, Aircraft
from geneticwing.flatness import FlatState, flat_state

__all__ = ["STRATOSURFER_APPROX", "Aircraft", "FlatState", "flat_state"]
