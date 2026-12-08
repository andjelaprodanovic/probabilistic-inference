"""Tracking a target moving along a line: a bootstrap particle filter with
three resampling strategies, and the exact Kalman filter for the same
linear-Gaussian model as a reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ConstantVelocityModel:
    """State x = (position, velocity). White-noise-acceleration dynamics,
    noisy position measurements:

        x_{k+1} = F x_k + w_k,   w_k ~ N(0, Q),   F = [[1, dt], [0, 1]]
        z_k     = p_k + v_k,     v_k ~ N(0, r^2)
    """

    dt: float = 1.0
    q: float = 0.05          # acceleration noise intensity
    r: float = 2.0           # measurement noise std
    m0: tuple = (0.0, 1.0)   # prior mean (position, velocity)
    p0: tuple = (4.0, 1.0)   # prior variances

    @property
    def F(self):
        return np.array([[1.0, self.dt], [0.0, 1.0]])

    @property
    def Q(self):
        dt = self.dt
        return self.q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])

    @property
    def H(self):
        return np.array([[1.0, 0.0]])

    def simulate(self, n_steps: int, rng: np.random.Generator):
        x = rng.multivariate_normal(self.m0, np.diag(self.p0))
        X, Z = np.empty((n_steps, 2)), np.empty(n_steps)
        for k in range(n_steps):
            if k > 0:
                x = self.F @ x + rng.multivariate_normal(np.zeros(2), self.Q)
            X[k] = x
            Z[k] = x[0] + self.r * rng.normal()
        return X, Z


def kalman_filter(model: ConstantVelocityModel, Z: np.ndarray):
    """Exact posterior means and covariances p(x_k | z_1..z_k)."""
    m, P = np.array(model.m0, float), np.diag(model.p0).astype(float)
    F, Q, H, R = model.F, model.Q, model.H, model.r**2
    means, covs = np.empty((len(Z), 2)), np.empty((len(Z), 2, 2))
    for k, z in enumerate(Z):
        if k > 0:
            m, P = F @ m, F @ P @ F.T + Q
        S = (H @ P @ H.T).item() + R
        K = (P @ H.T / S).ravel()
        m = m + K * (z - m[0])
        P = P - np.outer(K, H @ P)
        means[k], covs[k] = m, P
    return means, covs


def systematic_resample(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(w)
    positions = (rng.random() + np.arange(n)) / n
    idx = np.searchsorted(np.cumsum(w), positions)
    return np.minimum(idx, n - 1)


def particle_filter(model: ConstantVelocityModel, Z: np.ndarray, n_particles: int, rng: np.random.Generator,
                    resampling: str = "adaptive", ess_threshold: float = 0.5):
    """Bootstrap particle filter (proposal = dynamics, weight = likelihood).

    resampling: "none"      sequential importance sampling only; weights degenerate
                "always"    systematic resampling after every update
                "adaptive"  resample only when ESS < ess_threshold * N
    Returns posterior means (n_steps, 2), ESS per step, and the number of resampling steps.
    """
    N = n_particles
    x = rng.multivariate_normal(model.m0, np.diag(model.p0), size=N)
    logw = np.full(N, -np.log(N))
    L = np.linalg.cholesky(model.Q)
    means, ess = np.empty((len(Z), 2)), np.empty(len(Z))
    n_resample = 0
    for k, z in enumerate(Z):
        if k > 0:
            x = x @ model.F.T + rng.normal(size=(N, 2)) @ L.T
        logw = logw - 0.5 * ((z - x[:, 0]) / model.r) ** 2
        logw -= logw.max()
        w = np.exp(logw)
        w /= w.sum()
        means[k] = w @ x
        ess[k] = 1.0 / np.sum(w**2)
        if resampling == "always" or (resampling == "adaptive" and ess[k] < ess_threshold * N):
            x = x[systematic_resample(w, rng)]
            logw = np.full(N, -np.log(N))
            n_resample += 1
        else:
            logw = np.log(np.maximum(w, 1e-300))
    return means, ess, n_resample
