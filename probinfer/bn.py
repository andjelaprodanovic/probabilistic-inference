"""A small discrete Bayesian network with exact and sampling-based inference.

Every variable is binary (0 = '-', 1 = '+'). A CPT is an array whose axes are
the parents (in the order given) followed by the variable itself.
"""

from __future__ import annotations

import itertools
import string

import numpy as np


class BayesNet:
    def __init__(self, parents: dict[str, list[str]], cpts: dict[str, np.ndarray]):
        self.order = list(parents)  # must be topological
        self.parents = parents
        self.cpts = {v: np.asarray(cpts[v], float) for v in self.order}
        self.children = {v: [c for c in self.order if v in parents[c]] for v in self.order}
        for v in self.order:
            assert all(self.order.index(p) < self.order.index(v) for p in parents[v]), "order must be topological"
            assert self.cpts[v].shape == (2,) * (len(parents[v]) + 1)
            assert np.allclose(self.cpts[v].sum(axis=-1), 1.0), f"CPT of {v} does not sum to one"

    # ------------------------------------------------------------------ exact
    def joint_table(self) -> np.ndarray:
        """Full joint distribution as an array with one axis per variable."""
        letters = dict(zip(self.order, string.ascii_lowercase))
        terms = [("".join(letters[p] for p in self.parents[v]) + letters[v]) for v in self.order]
        out = "".join(letters[v] for v in self.order)
        return np.einsum(",".join(terms) + "->" + out, *[self.cpts[v] for v in self.order])

    def enumerate(self, query: str, evidence: dict[str, int]) -> np.ndarray:
        """P(query | evidence) by brute-force summation of the joint (reference only)."""
        J = self.joint_table()
        idx = tuple(evidence.get(v, slice(None)) for v in self.order)
        J = J[idx]
        free = [v for v in self.order if v not in evidence]
        p = J.sum(axis=tuple(i for i, v in enumerate(free) if v != query))
        return p / p.sum()

    def variable_elimination(self, query: str, evidence: dict[str, int], elim_order: list[str] | None = None):
        """Sum-product variable elimination with factors as (variables, array).

        Returns (P(query | evidence), P(evidence)).
        """
        factors = []
        for v in self.order:
            vars_ = self.parents[v] + [v]
            arr = self.cpts[v]
            for ev, val in evidence.items():  # condition every factor on the evidence
                if ev in vars_:
                    arr = np.take(arr, val, axis=vars_.index(ev))
                    vars_ = [x for x in vars_ if x != ev]
            factors.append((vars_, arr))
        hidden = [v for v in self.order if v != query and v not in evidence]
        for h in elim_order or hidden:
            involved = [f for f in factors if h in f[0]]
            factors = [f for f in factors if h not in f[0]]
            factors.append(_sum_out(_product(involved), h))
        vars_, arr = _product(factors)
        joint = arr if vars_ == [query] else arr.transpose([vars_.index(query)])
        return joint / joint.sum(), float(joint.sum())

    # --------------------------------------------------------------- sampling
    def ancestral_sample(self, n: int, rng: np.random.Generator, fixed: dict[str, int] | None = None):
        """n joint samples, parents before children. Variables in `fixed` are
        clamped instead of sampled (used by likelihood weighting)."""
        x = {}
        for v in self.order:
            if fixed and v in fixed:
                x[v] = np.full(n, fixed[v])
                continue
            p1 = self.cpts[v][tuple(x[p] for p in self.parents[v]) + (1,)]
            x[v] = (rng.random(n) < p1).astype(int)
        return x

    def rejection_sampling(self, query, evidence, n, rng):
        """Draw n samples, keep those that agree with the evidence."""
        x = self.ancestral_sample(n, rng)
        keep = np.all([x[e] == val for e, val in evidence.items()], axis=0)
        return (x[query][keep].mean() if keep.any() else np.nan), int(keep.sum())

    def likelihood_weighting(self, query, evidence, n, rng):
        """Clamp the evidence, sample the rest, weight by P(evidence | parents)."""
        x = self.ancestral_sample(n, rng, fixed=evidence)
        w = np.ones(n)
        for e, val in evidence.items():
            w *= self.cpts[e][tuple(x[p] for p in self.parents[e]) + (val,)]
        ess = w.sum() ** 2 / (w**2).sum()
        return float((w * x[query]).sum() / w.sum()), float(ess)

    def markov_blanket_conditional(self, v: str, x: dict[str, np.ndarray]) -> np.ndarray:
        """P(v = 1 | Markov blanket), vectorised over chains.

        P(v | mb(v)) ∝ P(v | parents(v)) * prod_{c in children(v)} P(c | parents(c)).
        """
        logp = np.zeros((len(next(iter(x.values()))), 2))
        for val in (0, 1):
            xv = dict(x)
            xv[v] = np.full_like(x[v], val)
            p = self.cpts[v][tuple(xv[p_] for p_ in self.parents[v]) + (val,)]
            for c in self.children[v]:
                p = p * self.cpts[c][tuple(xv[p_] for p_ in self.parents[c]) + (xv[c],)]
            logp[:, val] = np.log(np.maximum(p, 1e-300))
        logp -= logp.max(axis=1, keepdims=True)
        prob = np.exp(logp)
        return prob[:, 1] / prob.sum(axis=1)

    def gibbs(self, query, evidence, n_sweeps, rng, burn_in=0, n_chains=1, return_trace=False):
        """Systematic-scan Gibbs sampling, n_chains independent chains in parallel.

        Each sweep resamples every non-evidence variable from its Markov-blanket
        conditional. Returns the per-chain estimate of P(query = 1 | evidence)
        from the sweeps after burn-in (and optionally the query trace).
        """
        x = {v: (np.full(n_chains, evidence[v]) if v in evidence else rng.integers(0, 2, n_chains))
             for v in self.order}
        free = [v for v in self.order if v not in evidence]
        trace = np.empty((n_sweeps, n_chains), dtype=np.int8)
        for t in range(n_sweeps):
            for v in free:
                x[v] = (rng.random(n_chains) < self.markov_blanket_conditional(v, x)).astype(int)
            trace[t] = x[query]
        est = trace[burn_in:].mean(axis=0)
        return (est, trace) if return_trace else est


def _product(factors):
    vars_ = []
    for f in factors:
        vars_ += [v for v in f[0] if v not in vars_]
    letters = dict(zip(vars_, string.ascii_lowercase))
    spec = ",".join("".join(letters[v] for v in f[0]) for f in factors) + "->" + "".join(letters[v] for v in vars_)
    return vars_, np.einsum(spec, *[f[1] for f in factors])


def _sum_out(factor, v):
    vars_, arr = factor
    i = vars_.index(v)
    return [x for x in vars_ if x != v], arr.sum(axis=i)


def course_network(f_scale: float = 1.0, informative: bool = False) -> BayesNet:
    """The network from the course project:

        A -> B, A -> C, A -> D, B -> D, C -> E, D -> E, D -> F

    `f_scale` < 1 makes the evidence f- rarer (1 = original network).
    informative=False multiplies both P(f- | d-) and P(f- | d+) by f_scale, so
    f- becomes rarer but says nothing new about D. informative=True scales only
    P(f- | d+), so observing f- becomes strong evidence for d-.
    """
    P_F = np.array([[0.2, 0.8], [0.6, 0.4]])
    if informative:
        P_F[1, 0] *= f_scale
    else:
        P_F[:, 0] *= f_scale
    P_F[:, 1] = 1 - P_F[:, 0]
    D = np.zeros((2, 2, 2))
    D[0, 0], D[0, 1], D[1, 0], D[1, 1] = [0.1, 0.9], [0.5, 0.5], [0.2, 0.8], [0.8, 0.2]
    E = np.zeros((2, 2, 2))
    E[0, 0], E[0, 1], E[1, 0], E[1, 1] = [0.3, 0.7], [0.8, 0.2], [0.6, 0.4], [0.6, 0.4]
    return BayesNet(
        parents={"A": [], "B": ["A"], "C": ["A"], "D": ["A", "B"], "E": ["C", "D"], "F": ["D"]},
        cpts={"A": [0.3, 0.7], "B": [[0.3, 0.7], [0.8, 0.2]], "C": [[0.4, 0.6], [0.6, 0.4]], "D": D, "E": E, "F": P_F},
    )


def all_assignments(n):
    return itertools.product((0, 1), repeat=n)
