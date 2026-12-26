"""Local NLP planners (SciPy's SLSQP): the S0 glide (:mod:`.glide`) and the soaring genome (:mod:`.local`)."""

from geneticwing.planning.glide import GlidePlan, GlideProblem, plan_glide

__all__ = ["GlidePlan", "GlideProblem", "plan_glide"]
