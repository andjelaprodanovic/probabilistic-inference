"""Particle filter with three resampling strategies vs the exact Kalman filter."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probinfer import ConstantVelocityModel, kalman_filter, particle_filter  # noqa: E402
from probinfer.paths import RESULTS_DIR  # noqa: E402

STRATEGIES = ["none", "always", "adaptive"]
RUNS, STEPS = 100, 100
SIZES = [30, 100, 300, 1000, 3000]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    model = ConstantVelocityModel()
    rng = np.random.default_rng(1)
    res = {"sizes": SIZES, "strategies": STRATEGIES, "model": model.__dict__}

    # one example run for the figure
    X, Z = model.simulate(STEPS, rng)
    km, kc = kalman_filter(model, Z)
    res["example"] = {"X": X, "Z": Z, "kf": km, "kf_std": np.sqrt(kc[:, 0, 0]),
                      "pf": {s: particle_filter(model, Z, 1000, np.random.default_rng(7), s) for s in STRATEGIES}}

    rows = []
    ess_curves = {s: [] for s in STRATEGIES}
    for run in range(RUNS):
        X, Z = model.simulate(STEPS, rng)
        km, _ = kalman_filter(model, Z)
        rows.append({"run": run, "N": 0, "method": "Kalman filter", "rmse_truth": rmse(km[:, 0], X[:, 0]),
                     "rmse_kf": 0.0, "n_resample": 0})
        rows.append({"run": run, "N": 0, "method": "measurements only", "rmse_truth": rmse(Z, X[:, 0]),
                     "rmse_kf": rmse(Z, km[:, 0]), "n_resample": 0})
        for N in SIZES:
            for s in STRATEGIES:
                pm, ess, nr = particle_filter(model, Z, N, rng, s)
                rows.append({"run": run, "N": N, "method": s, "rmse_truth": rmse(pm[:, 0], X[:, 0]),
                             "rmse_kf": rmse(pm[:, 0], km[:, 0]), "n_resample": nr})
                if N == 1000:
                    ess_curves[s].append(ess / N)
    res["rows"] = rows
    res["ess"] = {s: np.array(v) for s, v in ess_curves.items()}
    df = pd.DataFrame(rows)
    print(df.groupby(["method", "N"])[["rmse_truth", "rmse_kf", "n_resample"]].mean().round(3))
    with open(RESULTS_DIR / "tracking.pkl", "wb") as f:
        pickle.dump(res, f)


if __name__ == "__main__":
    main()
