"""Figures and results/summary.md."""

import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probinfer.paths import FIGURES_DIR, RESULTS_DIR  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C = {"Rejection sampling": "#2a6f97", "Likelihood weighting": "#2a9d8f", "Gibbs sampling": "#9c6644",
     "none": "#e76f51", "always": "#2a6f97", "adaptive": "#2a9d8f"}
LABEL = {"none": "no resampling", "always": "resample every step", "adaptive": "resample when ESS < N/2"}


def fig_bn(bn):
    fig = plt.figure(figsize=(13, 3.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.9, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    pos = {"A": (1, 3), "B": (0.3, 2), "C": (1.7, 2), "D": (0.7, 1), "E": (1.7, 0), "F": (0.2, 0)}
    edges = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "D"), ("C", "E"), ("D", "E"), ("D", "F")]
    for a, b in edges:
        ax.annotate("", xy=pos[b], xytext=pos[a], arrowprops=dict(arrowstyle="-|>", color="#495057", lw=1.3,
                                                                  shrinkA=13, shrinkB=13))
    for v, (x, y) in pos.items():
        ev = v in "EF"
        ax.add_patch(plt.Circle((x, y), 0.27, color="#e9c46a" if ev else ("#2a6f97" if v == "B" else "#dee2e6"), zorder=3))
        ax.text(x, y, v, ha="center", va="center", zorder=4, weight="bold", color="white" if v == "B" else "black")
    ax.text(1.0, -0.75, "query: B    evidence: E = e−, F = f−", ha="center", fontsize=8.5)
    ax.set_xlim(-0.3, 2.3)
    ax.set_ylim(-1, 3.4)
    ax.set_aspect("equal")
    ax.axis("off")
    bins = np.linspace(0.2, 0.28, 25)
    for i, (name, est) in enumerate(bn["course"].items()):
        a = fig.add_subplot(gs[i + 1])
        color = C[name.split(" (")[0]]
        a.hist(est, bins=bins, color=color, alpha=0.8)
        a.axvline(bn["exact"], color="black", ls="--", lw=1.2, label=f"exact {bn['exact']:.4f}")
        a.set_title(name, fontsize=9)
        a.text(0.97, 0.95, f"mean {est.mean():.4f}\nstd {est.std(ddof=1):.4f}", transform=a.transAxes,
               ha="right", va="top", fontsize=8.5)
        a.set_xlabel("estimate of P(b+ | e−, f−)")
        if i == 0:
            a.set_ylabel("runs (of 100)")
            a.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_bayes_net.png", dpi=150)
    plt.close(fig)


def fig_sampling(bn):
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9))
    n = np.array(bn["sizes"])
    for k, v in bn["rmse"].items():
        axes[0].plot(n, v, "o-", color=C[k], label=k)
    axes[0].plot(n, 0.75 / np.sqrt(n), ":", color="grey", label="∝ 1/√N")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("N (samples, or Gibbs sweeps)")
    axes[0].set_ylabel("RMSE over 200 runs")
    axes[0].set_title("Error vs sample size")
    axes[0].legend(fontsize=8)
    rho = bn["gibbs_autocorr"]
    axes[1].bar(np.arange(len(rho)), rho, color=C["Gibbs sampling"])
    axes[1].set_xlim(-0.5, 15.5)
    axes[1].set_xlabel("lag (sweeps)")
    axes[1].set_ylabel("autocorrelation of B")
    axes[1].set_title(f"Gibbs chain mixing (τ = {bn['gibbs_tau']:.2f} sweeps)")
    pe = [bn["rare"][s]["p_evidence"] for s in bn["scales"]]
    for k in ["Rejection sampling", "Likelihood weighting", "Gibbs sampling"]:
        axes[2].plot(pe, [bn["rare"][s][k] for s in bn["scales"]], "o-", color=C[k], label=k)
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].invert_xaxis()
    axes[2].set_xlabel("P(evidence)  (rarer →)")
    axes[2].set_ylabel("RMSE, N = 1000")
    axes[2].set_title("Rarer evidence: P(f− | D) × s for both D")
    axes[2].legend(fontsize=8)
    sc = bn["scales"]
    for k in ["Rejection sampling", "Likelihood weighting", "Gibbs sampling"]:
        axes[3].plot(sc, [bn["informative"][s][k] for s in sc], "o-", color=C[k], label=k)
    ax2 = axes[3].twinx()
    ax2.plot(sc, [bn["informative"][s]["lw_ess"] / 1000 for s in sc], "s:", color=C["Likelihood weighting"],
             alpha=0.6, label="LW: ESS / N (right axis)")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("ESS / N")
    ax2.spines["right"].set_visible(True)
    axes[3].set_xscale("log")
    axes[3].set_yscale("log")
    axes[3].invert_xaxis()
    axes[3].set_xlabel("s  (stronger evidence for d− →)")
    axes[3].set_ylabel("RMSE, N = 1000")
    axes[3].set_title("Informative evidence: P(f− | d+) × s")
    h1, l1 = axes[3].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[3].legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_sampling.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_tracking(tr):
    ex = tr["example"]
    k = np.arange(len(ex["Z"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    ax.scatter(k, ex["Z"], s=8, color="#adb5bd", label="measurements")
    ax.plot(k, ex["X"][:, 0], color="black", lw=1.5, label="true position")
    ax.fill_between(k, ex["kf"][:, 0] - 2 * ex["kf_std"], ex["kf"][:, 0] + 2 * ex["kf_std"], color="#2a6f97",
                    alpha=0.15, lw=0, label="Kalman ± 2σ")
    ax.plot(k, ex["kf"][:, 0], color="#2a6f97", lw=1.2, label="Kalman filter (exact)")
    for s in ["none", "adaptive"]:
        ax.plot(k, ex["pf"][s][0][:, 0], color=C[s], lw=1.2, ls="--", label=f"PF, {LABEL[s]}")
    ax.set_xlabel("time step")
    ax.set_ylabel("position")
    ax.set_title("One run, N = 1000 particles")
    ax.legend(fontsize=8, ncol=2)
    for s in tr["strategies"]:
        e = tr["ess"][s]
        axes[1].plot(np.arange(e.shape[1]), e.mean(0), color=C[s], label=LABEL[s])
    axes[1].set_yscale("log")
    axes[1].set_xlabel("time step")
    axes[1].set_ylabel("ESS / N (mean of 100 runs)")
    axes[1].set_title("Weight degeneracy")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_tracking.png", dpi=150)
    plt.close(fig)

    df = pd.DataFrame(tr["rows"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    kf = df[df.method == "Kalman filter"].rmse_truth.mean()
    for s in tr["strategies"]:
        d = df[df.method == s].groupby("N")[["rmse_truth", "rmse_kf"]].mean()
        axes[0].plot(d.index, d.rmse_kf, "o-", color=C[s], label=LABEL[s])
        axes[1].plot(d.index, d.rmse_truth, "o-", color=C[s], label=LABEL[s])
    n = np.array(tr["sizes"])
    axes[0].plot(n, 3.2 / np.sqrt(n), ":", color="grey", label="∝ 1/√N")
    axes[1].axhline(kf, color="black", ls="--", lw=1, label=f"Kalman filter ({kf:.2f})")
    axes[1].axhline(df[df.method == "measurements only"].rmse_truth.mean(), color="#adb5bd", ls="--", lw=1,
                    label="raw measurements")
    axes[0].set_ylabel("RMSE to the Kalman mean")
    axes[1].set_ylabel("RMSE to the true position")
    axes[0].set_title("Distance from the exact posterior mean")
    axes[1].set_title("Tracking error")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("particles N")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_particles.png", dpi=150)
    plt.close(fig)


def summary(bn, tr):
    L = ["# Results summary", "", "Generated by `scripts/3_figures.py`.", "", "## Bayesian network", "",
         f"Exact P(b+ | e−, f−) = {bn['exact']:.6f}, P(e−, f−) = {bn['p_evidence']:.6f}.", "",
         "Course-project settings (100 runs):", "", "| method | mean | std |", "|---|---|---|"]
    for k, v in bn["course"].items():
        L.append(f"| {k} | {v.mean():.4f} | {v.std(ddof=1):.4f} |")
    L += ["", "RMSE vs N (200 runs):", "", "| method | " + " | ".join(map(str, bn["sizes"])) + " |",
          "|---" * (len(bn["sizes"]) + 1) + "|"]
    for k, v in bn["rmse"].items():
        L.append(f"| {k} | " + " | ".join(f"{x:.4f}" for x in v) + " |")
    L += ["", f"Gibbs integrated autocorrelation time of B: {bn['gibbs_tau']:.2f} sweeps.", "",
          ]
    for key, title in [("rare", "Rarer evidence, P(f− | D) × s for both values of D"),
                       ("informative", "Informative evidence, P(f− | d+) × s")]:
        L += [f"{title} (N = 1000, 200 runs; RMSE):", "",
              "| s | P(evidence) | exact | rejection | likelihood weighting | LW ESS / N | Gibbs | rejection runs with no accepted sample |",
              "|---|---|---|---|---|---|---|---|"]
        for s in bn["scales"]:
            r = bn[key][s]
            L.append(f"| {s} | {r['p_evidence']:.5f} | {r['exact']:.4f} | {r['Rejection sampling']:.4f} | "
                     f"{r['Likelihood weighting']:.4f} | {r['lw_ess'] / 1000:.2f} | {r['Gibbs sampling']:.4f} | "
                     f"{r['Rejection sampling failed runs']} |")
        L.append("")
    df = pd.DataFrame(tr["rows"])
    t = df.groupby(["method", "N"])[["rmse_truth", "rmse_kf", "n_resample"]].mean()
    L += ["", "## Particle filter (100 runs × 100 steps)", "",
          "| method | particles | RMSE to truth | RMSE to Kalman mean | resampling steps |", "|---|---|---|---|---|"]
    for (m, n), r in t.iterrows():
        L.append(f"| {LABEL.get(m, m)} | {n or '–'} | {r.rmse_truth:.3f} | {r.rmse_kf:.3f} | {r.n_resample:.1f} |")
    L.append("")
    (RESULTS_DIR / "summary.md").write_text("\n".join(L))


def main():
    FIGURES_DIR.mkdir(exist_ok=True)
    bn = pickle.load(open(RESULTS_DIR / "bayes_net.pkl", "rb"))
    tr = pickle.load(open(RESULTS_DIR / "tracking.pkl", "rb"))
    fig_bn(bn)
    fig_sampling(bn)
    fig_tracking(tr)
    summary(bn, tr)


if __name__ == "__main__":
    main()
