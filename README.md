# Exact vs approximate inference, from scratch

Two classic inference problems where the exact answer is available, so that every sampling method
can be checked against it rather than against another estimate:

1. **A discrete Bayesian network.** Variable elimination against rejection sampling, likelihood
   weighting and Gibbs sampling.
2. **Tracking a moving target.** A bootstrap particle filter with three resampling strategies
   against the exact Kalman filter for the same linear-Gaussian model.

This grew out of an Artificial Intelligence course project (School of Electrical Engineering,
University of Belgrade). The Bayesian-network part is based on my original code. I rewrote it as a
small package with a general variable-elimination routine and vectorised samplers, and added two
studies: how the error scales with the number of samples, and what happens when the evidence becomes
rare. The particle filter was rebuilt from the report and now has the Kalman filter as an exact
reference.

## 1. Bayesian network

![Bayesian network](figures/fig1_bayes_net.png)

Six binary variables (A → B, A → C, A → D, B → D, C → E, D → E, D → F), with the CPTs from the
course project. Query: **P(b+ | e−, f−)**.

**Exact.** Variable elimination ([`probinfer/bn.py`](probinfer/bn.py)) works on general factors
with any elimination order. It gives **0.239090** with P(e−, f−) = 0.311280. The tests check it
against brute-force enumeration of the joint and against the original hand-derived `einsum`
elimination.

**Approximate**, each with 100 repetitions at the course-project settings (left figure):

| method | mean | std |
|---|---|---|
| Rejection sampling, N = 3200 | 0.2400 | 0.0112 |
| Likelihood weighting, N = 1000 | 0.2376 | 0.0129 |
| Gibbs sampling, 10 000 sweeps (burn-in 1000) | 0.2398 | 0.0066 |

All three are unbiased within noise. The original report suspected a small Gibbs bias, but
with 100 chains it is not there.

### How the error scales, and what breaks each method

![Sampling studies](figures/fig2_sampling.png)

- **Error vs N** (200 runs per point). All three methods follow the Monte Carlo rate 1/√N. At
  the same N, likelihood weighting has the lowest error: it wastes no samples, and here its weights
  are fairly even (ESS ≈ 0.78 N). Rejection sampling keeps only P(e) ≈ 31 % of its samples, and its
  error matches √(p(1−p)/(N·P(e))) ≈ 0.024 at N = 1000.
- **Gibbs mixing.** Successive values of B are correlated (lag-1 autocorrelation 0.37). The
  integrated autocorrelation time is **2.15 sweeps**, so 10 000 sweeps are worth about 4 640
  independent samples.
- **Rarer evidence** (P(f− | D) × s for both values of D). Rejection sampling degrades as
  1/√P(e). At P(e) = 0.003, 6 of 200 runs accept no sample at all. Likelihood weighting and Gibbs
  are unaffected, because scaling the likelihood uniformly leaves the importance weights' *relative*
  sizes unchanged.
- **Informative evidence** (only P(f− | d+) × s, so f− becomes strong evidence for d−). Now the
  weights become uneven: likelihood weighting's ESS falls from 0.78 N to 0.36 N and its error
  nearly doubles, until Gibbs sampling catches up with it. Rarity hurts rejection sampling, but
  *surprising* evidence is what hurts likelihood weighting.

## 2. Particle filter vs Kalman filter

![Tracking](figures/fig3_tracking.png)

A target moves along a line with nearly constant velocity (white-noise acceleration, q = 0.05),
and its position is measured with noise σ = 2 at every step. For this linear-Gaussian model the
**Kalman filter** gives the exact posterior. A test checks it against conditioning the full joint
Gaussian. The **bootstrap particle filter** ([`probinfer/tracking.py`](probinfer/tracking.py))
proposes from the dynamics and weights by the measurement likelihood. It is run with three
resampling strategies: none, systematic resampling at every step, and resampling only when the
effective sample size falls below N/2.

![Particles](figures/fig4_particles.png)

100 runs × 100 steps:

| | N = 30 | N = 300 | N = 3000 |
|---|---|---|---|
| no resampling: RMSE to the Kalman mean | 13.0 | 5.97 | 3.72 |
| resample every step | 0.83 | 0.19 | 0.061 |
| resample when ESS < N/2 | **0.72** | **0.16** | **0.050** |

- **Without resampling** the weights collapse onto a single particle within about 20 steps (ESS/N
  falls to 10⁻³, right panel above). The filter then just follows that particle, and its tracking
  error (3.9 to 13) is worse than the raw measurements (2.0).
- **With resampling** the particle filter converges to the exact Kalman mean at the 1/√N rate.
  Its tracking error (1.23 at N ≥ 300) matches the Kalman filter's, roughly 40 % below the raw
  measurements.
- **Adaptive resampling** is about 15 % closer to the exact answer than resampling every step, and
  resamples on only about 31 % of the steps. Every resampling step adds noise, so it pays to resample
  only when the weights have actually degenerated.

The Kalman filter is the right tool here. The point of the comparison is to validate the particle
filter in a case where the exact answer is known, before using it on a non-linear or non-Gaussian
model where no exact filter exists.

## Repository layout

```
probinfer/
  bn.py          BayesNet: enumeration, variable elimination (any order), ancestral/rejection sampling,
                 likelihood weighting, vectorised multi-chain Gibbs; the course-project network
  tracking.py    constant-velocity model, Kalman filter, bootstrap particle filter, systematic resampling
scripts/
  1_bayes_net.py     course settings, error vs N, Gibbs autocorrelation, rare/informative evidence
  2_tracking.py      particle filter vs Kalman filter, 100 runs x 5 particle counts x 3 strategies
  3_figures.py       figures/ and results/summary.md
tests/           exact methods agree, Markov-blanket conditionals = joint, samplers converge,
                 Kalman = batch Gaussian conditioning, particle filter -> Kalman as N grows
```

## Running it

```bash
git clone https://github.com/andjelaprodanovic/probabilistic-inference.git
cd probabilistic-inference
pip install -e ".[test]"
make all        # tests, experiments (about 30 seconds) and figures
```

## References

- D. Koller, N. Friedman (2009). *Probabilistic Graphical Models.* MIT Press.
- S. Russell, P. Norvig (2021). *Artificial Intelligence: A Modern Approach*, 4th ed., ch. 13–14.
- A. Doucet, A. M. Johansen (2011). A tutorial on particle filtering and smoothing: fifteen years later.
- R. E. Kalman (1960). A new approach to linear filtering and prediction problems.

## License

MIT, see [LICENSE](LICENSE).
