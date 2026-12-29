import numpy as np
import pandas as pd
import pytest

from rcr.obd import policy_at
from rcr.ope import dr, ess, ipw, msm_bounds, overlap, snipw, summarize


def bandit(n=200_000, seed=0):
    """Two contexts, three actions, known click rates and a logging policy that depends on context."""
    r = np.random.default_rng(seed)
    x = r.integers(0, 2, n)
    q = np.array([[0.10, 0.30, 0.50], [0.40, 0.20, 0.05]])
    pb = np.array([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]])
    pe = np.array([[0.2, 0.3, 0.5], [0.5, 0.3, 0.2]])
    a = (r.random(n)[:, None] > pb[x].cumsum(1)).sum(1)
    y = (r.random(n) < q[x, a]).astype(float)
    return x, a, y, q, pb, pe, float((pe * q).sum(1).mean())


def test_estimators_recover_known_value_and_naive_does_not():
    x, a, y, q, pb, pe, truth = bandit()
    w = pe[x, a] / pb[x, a]
    v = (pe * q).sum(1)
    for psi in (ipw(y, w), snipw(y, w), dr(y, w, q[x, a], v[x])):
        m, se = summarize(psi)
        assert abs(m - truth) < 4 * se
    assert abs(y.mean() - truth) > 0.05


def test_doubly_robust_with_one_wrong_model():
    x, a, y, q, pb, pe, truth = bandit()
    w = pe[x, a] / pb[x, a]
    bad_q = np.full_like(q, 0.9)
    bad_w = pe[x, a] * 3
    one = summarize(dr(y, w, bad_q[x, a], (pe * bad_q).sum(1)[x]))
    two = summarize(dr(y, bad_w, q[x, a], (pe * q).sum(1)[x]))
    both = summarize(dr(y, bad_w, bad_q[x, a], (pe * bad_q).sum(1)[x]))
    assert abs(one[0] - truth) < 4 * one[1]
    assert abs(two[0] - truth) < 4 * two[1]
    assert abs(both[0] - truth) > 0.02


def test_sensitivity_bounds_match_brute_force():
    r, w = np.array([1.0, 0, 1, 0, 0]), np.array([1.0, 2, 0.5, 3, 1])
    vals = []
    for bits in range(2 ** 5):
        f = np.array([1.5 if bits >> k & 1 else 1 / 1.5 for k in range(5)])
        vals.append((w * f * r).sum() / (w * f).sum())
    assert msm_bounds(r, w, 1.5) == pytest.approx((min(vals), max(vals)))


def test_overlap_diagnostics():
    assert ess(np.ones(10)) == pytest.approx(10)
    assert overlap(np.r_[np.ones(999), 1000.0])["share_of_weight_in_top_0.1pct_rows"] > 0.5


def test_policy_lookup_reads_only_the_past():
    log = pd.DataFrame({"sec": [0.0, 1.0, 10.0, 11.0], "item": [0, 1, 0, 1], "pos": 1, "p": [0.8, 0.2, 0.1, 0.9]})
    at = np.array([5.0, 10.0, 20.0])
    p = policy_at(log, at, np.ones(3, int), 2)
    assert p == pytest.approx(np.array([[0.8, 0.2], [0.8, 0.2], [0.1, 0.9]]))
    future = policy_at(log, at[:1], np.ones(1, int), 2, lag=-1)
    assert future == pytest.approx(np.array([[0.1, 0.9]]))
