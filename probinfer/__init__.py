"""Exact and approximate inference from scratch: a discrete Bayesian network
(variable elimination, rejection sampling, likelihood weighting, Gibbs sampling)
and particle filtering checked against an exact Kalman filter."""

from .bn import BayesNet, course_network
from .tracking import ConstantVelocityModel, kalman_filter, particle_filter

__all__ = ["BayesNet", "course_network", "ConstantVelocityModel", "kalman_filter", "particle_filter"]
