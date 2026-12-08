"""Exact vs approximate inference of P(b+ | e-, f-) on the course-project network."""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probinfer import course_network  # noqa: E402
from probinfer.paths import RESULTS_DIR  # noqa: E402

EVIDENCE = {"E": 0, "F": 0}
RUNS = 200


def estimators(bn, n, rng, runs=RUNS):
    rej = np.array([bn.rejection_sampling("B", EVIDENCE, n, rng)[0] for _ in range(runs)])
    lw = np.array([bn.likelihood_weighting("B", EVIDENCE, n, rng)[0] for _ in range(runs)])
    gibbs = bn.gibbs("B", EVIDENCE, n, rng, burn_in=max(1, n // 10), n_chains=runs)
    return {"Rejection sampling": rej, "Likelihood weighting": lw, "Gibbs sampling": gibbs}


def autocorr(trace, max_lag=50):
    x = trace - trace.mean(axis=0)
    var = (x**2).mean(axis=0)
    return np.array([np.mean((x[: len(x) - k] * x[k:]).mean(axis=0) / var) for k in range(max_lag + 1)])


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    bn = course_network()
    exact, p_ev = bn.variable_elimination("B", EVIDENCE)
    assert np.allclose(exact, bn.enumerate("B", EVIDENCE))
    print(f"exact P(b+ | e-, f-) = {exact[1]:.6f},  P(e-, f-) = {p_ev:.6f}")
    res = {"exact": float(exact[1]), "p_evidence": p_ev}

    # 1) the course-project settings, 100 repetitions each
    res["course"] = {
        "Rejection sampling (N=3200)": np.array([bn.rejection_sampling("B", EVIDENCE, 3200, rng)[0] for _ in range(100)]),
        "Likelihood weighting (N=1000)": np.array([bn.likelihood_weighting("B", EVIDENCE, 1000, rng)[0] for _ in range(100)]),
        "Gibbs sampling (10000 sweeps, burn-in 1000)": bn.gibbs("B", EVIDENCE, 10_000, rng, burn_in=1000, n_chains=100),
    }
    for k, v in res["course"].items():
        print(f"{k:45s} mean {v.mean():.4f}  std {v.std(ddof=1):.4f}")

    # 2) error vs number of samples
    sizes = [100, 300, 1000, 3000, 10_000, 30_000]
    res["sizes"] = sizes
    res["rmse"] = {}
    for n in sizes:
        for k, v in estimators(bn, n, rng).items():
            res["rmse"].setdefault(k, []).append(float(np.sqrt(np.nanmean((v - exact[1]) ** 2))))
        print("N =", n, {k: round(v[-1], 4) for k, v in res["rmse"].items()})

    # 3) Gibbs mixing: autocorrelation of the query variable
    _, trace = bn.gibbs("B", EVIDENCE, 20_000, rng, burn_in=0, n_chains=50, return_trace=True)
    rho = autocorr(trace[1000:].astype(float))
    tau = 1 + 2 * rho[1:][np.cumsum(rho[1:] < 0.01) == 0].sum()
    res["gibbs_autocorr"], res["gibbs_tau"] = rho, float(tau)
    print(f"Gibbs integrated autocorrelation time for B: {tau:.2f} sweeps")

    # 4) rarer evidence: (a) uniformly rarer, (b) rarer and informative about D
    scales = [1.0, 0.3, 0.1, 0.03, 0.01]
    res["scales"] = scales
    for key, informative in [("rare", False), ("informative", True)]:
        res[key] = {}
        for s in scales:
            bn_s = course_network(f_scale=s, informative=informative)
            ex, pe = bn_s.variable_elimination("B", EVIDENCE)
            est = estimators(bn_s, 1000, rng)
            row = {"p_evidence": pe, "exact": float(ex[1]),
                   "lw_ess": float(np.mean([bn_s.likelihood_weighting("B", EVIDENCE, 1000, rng)[1] for _ in range(50)]))}
            for k, v in est.items():
                row[k] = float(np.sqrt(np.nanmean((v - ex[1]) ** 2)))
                row[k + " failed runs"] = int(np.isnan(v).sum())
            res[key][s] = row
            print(f"{key:11s} scale {s:5}: P(e) = {pe:.5f}  exact {ex[1]:.4f}  LW ESS {row['lw_ess']:.0f}",
                  {k: round(row[k], 4) for k in est})
    with open(RESULTS_DIR / "bayes_net.pkl", "wb") as f:
        pickle.dump(res, f)


if __name__ == "__main__":
    main()
