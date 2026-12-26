"""Analytic wind fields: uniform wind, thermals, ridge lift, Dryden turbulence.

Every field is a :class:`WindField`: call it with ENU positions ``(..., 3)`` in
metres and times in seconds, get the air velocity ``(..., 3)`` in m/s (up is
positive). Fields add up with ``+``. The sources of the formulas are cited in
each module; fields built from a weather forecast are in
:mod:`geneticwing.weather`.
"""

from geneticwing.wind.base import CompositeWind, UniformWind, WindField
from geneticwing.wind.ridge import RidgeLift
from geneticwing.wind.thermal import Thermal
from geneticwing.wind.turbulence import DrydenTurbulence, dryden_scales

__all__ = [
    "CompositeWind",
    "DrydenTurbulence",
    "RidgeLift",
    "Thermal",
    "UniformWind",
    "WindField",
    "dryden_scales",
]
