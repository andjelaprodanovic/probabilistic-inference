import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probinfer import BayesNet, ConstantVelocityModel, course_network, kalman_filter, particle_filter  # noqa: E402
from probinfer.tracking import systematic_resample  # noqa: E402

EV = {"E": 0, "F": 0}


def course_einsum():
    """The original course-project computation, kept verbatim as a reference."""
    bn = course_network()
    c = bn.cpts
    f_E, f_F = c["E"][:, :, 0], c["F"][:, 0]
    tau_1 = np.einsum("ac,cd->ad", c["C"], f_E)
    tau_2 = np.einsum("a,ab,abd,ad->bd", c["A"], c["B"], c["D"], tau_1)
    joint = np.einsum("bd,d->b", tau_2, f_F)
    return joint[1] / joint.sum(), joint.sum()


def test_exact_methods_agree():
    bn = course_network()
    ve, pe = bn.variable_elimination("B", EV)
    ref, pe_ref = course_einsum()
    assert ve[1] == pytest.approx(ref) == pytest.approx(bn.enumerate("B", EV)[1])
    assert pe == pytest.approx(pe_ref)
    assert ve[1] == pytest.approx(0.239090, abs=1e-6)
    assert bn.joint_table().sum() == pytest.approx(1.0)


def test_elimination_order_does_not_matter():
    bn = course_network()
    a, _ = bn.variable_elimination("B", EV, ["A", "C", "D"])
    b, _ = bn.variable_elimination("B", EV, ["D", "C", "A"])
    assert np.allclose(a, b)
    for q in "ACD":
        assert np.allclose(bn.variable_elimination(q, EV)[0], bn.enumerate(q, EV))


def test_markov_blanket_conditional_matches_joint():
    bn = course_network()
    J = bn.joint_table()
    x = {"A": np.array([1]), "B": np.array([0]), "C": np.array([1]), "D": np.array([0]), "E": np.array([0]),
         "F": np.array([0])}
    for v_i, v in enumerate(bn.order):
        idx = [x[u][0] for u in bn.order]
        p = []
        for val in (0, 1):
            idx[v_i] = val
            p.append(J[tuple(idx)])
        assert bn.markov_blanket_conditional(v, x)[0] == pytest.approx(p[1] / sum(p))


@pytest.mark.parametrize("method", ["rejection_sampling", "likelihood_weighting"])
def test_samplers_are_consistent(method):
    bn = course_network()
    rng = np.random.default_rng(0)
    est = getattr(bn, method)("B", EV, 200_000, rng)[0]
    assert est == pytest.approx(0.23909, abs=0.006)


def test_gibbs_is_consistent():
    bn = course_network()
    est = bn.gibbs("B", EV, 4000, np.random.default_rng(0), burn_in=200, n_chains=20)
    assert est.mean() == pytest.approx(0.23909, abs=0.006)


def test_rare_evidence_network_is_valid():
    bn = course_network(f_scale=0.01)
    _, pe = bn.variable_elimination("B", EV)
    assert pe == pytest.approx(0.0031128, rel=1e-3)


def test_invalid_cpt_rejected():
    with pytest.raises(AssertionError):
        BayesNet({"A": []}, {"A": [0.3, 0.6]})


def test_kalman_matches_batch_gaussian_conditioning():
    """KF posterior of the last state equals conditioning the joint Gaussian on all measurements."""
    m = ConstantVelocityModel()
    rng = np.random.default_rng(3)
    _, Z = m.simulate(6, rng)
    km, kc = kalman_filter(m, Z)
    n = len(Z)
    # joint prior over states x_0..x_{n-1}
    mu = [np.array(m.m0)]
    cov = {(0, 0): np.diag(m.p0)}
    for k in range(1, n):
        mu.append(m.F @ mu[-1])
        cov[(k, k)] = m.F @ cov[(k - 1, k - 1)] @ m.F.T + m.Q
        for j in range(k):
            cov[(k, j)] = m.F @ cov[(k - 1, j)]
            cov[(j, k)] = cov[(k, j)].T
    S = np.block([[cov[(i, j)] for j in range(n)] for i in range(n)])
    mu = np.concatenate(mu)
    Hb = np.zeros((n, 2 * n))
    Hb[np.arange(n), 2 * np.arange(n)] = 1
    K = S @ Hb.T @ np.linalg.inv(Hb @ S @ Hb.T + m.r**2 * np.eye(n))
    post_mu = mu + K @ (Z - Hb @ mu)
    post_S = S - K @ Hb @ S
    assert np.allclose(km[-1], post_mu[-2:])
    assert np.allclose(kc[-1], post_S[-2:, -2:])


def test_systematic_resample_counts():
    rng = np.random.default_rng(0)
    w = np.array([0.5, 0.25, 0.25, 0.0])
    idx = systematic_resample(w, rng)
    counts = np.bincount(idx, minlength=4)
    assert counts[3] == 0 and counts[0] == 2 and counts.sum() == 4


def test_particle_filter_approaches_kalman():
    m = ConstantVelocityModel()
    rng = np.random.default_rng(1)
    _, Z = m.simulate(50, rng)
    km, _ = kalman_filter(m, Z)
    small, _, _ = particle_filter(m, Z, 100, np.random.default_rng(2), "adaptive")
    large, ess, nr = particle_filter(m, Z, 5000, np.random.default_rng(2), "adaptive")
    err = lambda p: np.sqrt(np.mean((p[:, 0] - km[:, 0]) ** 2))  # noqa: E731
    assert err(large) < err(small) and err(large) < 0.1
    assert 0 < nr < 50 and (ess <= 5000 + 1e-6).all()
