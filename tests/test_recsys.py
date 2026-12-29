import numpy as np
import pytest
import torch

from rcr.data import eval_cases, time_split
from rcr.metrics import bootstrap_ci, rank_metrics
from rcr.recsys import SASRec, TopK, als, popularity, windows


def toy_split(n=4000, seed=0):
    r = np.random.default_rng(seed)
    return time_split(r.integers(1, 60, n), r.integers(100, 160, n), r.permutation(n))


def test_time_split_has_no_future_in_training():
    s = toy_split()
    assert s.part("train")[2].max() < s.part("val")[2].min() < s.part("test")[2].min()
    assert sum(len(s.part(p)[0]) for p in ("train", "val", "test")) == len(s.user)


def test_eval_cases_targets_are_unseen_and_known():
    _, cases, info = eval_cases(toy_split(), "train", "val")
    assert cases
    for _, h, t in cases:
        assert not set(h) & set(t) and max(t) <= info["n_items"] and min(t) >= 1


def test_metrics_by_hand():
    # item 1 is in the history and must be masked although it has the best score
    scores = np.array([[0, 9.0, 5, 4, 3, 2, 1]])
    m = rank_metrics(scores, [(0, [1], [3, 6])], ks=(2,))
    assert m["recall@2"][0] == 0.5
    assert m["ndcg@2"][0] == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))


def test_bootstrap_interval_contains_mean():
    m, lo, hi = bootstrap_ci(np.random.default_rng(0).normal(1, 1, 400))
    assert lo < m < hi and hi - lo == pytest.approx(2 * 1.96 / 20, rel=0.15)


def test_transformer_is_causal_and_ignores_padding():
    m = SASRec(50, d=16, max_len=10).eval()
    a = torch.randint(1, 51, (2, 10))
    b = a.clone()
    b[:, 7:] = torch.randint(1, 51, (2, 3))
    assert torch.allclose(m.hidden(a)[:, :7], m.hidden(b)[:, :7], atol=1e-6)
    p = a.clone()
    p[:, :6] = 0
    with torch.no_grad():
        want = m(p)
        m.item.weight[0] += 5          # changing the padding vector must not matter
        got = m(p)
    assert torch.allclose(got[:, 1:], want[:, 1:], atol=1e-5)


def test_topk_never_returns_seen_or_padding():
    m = TopK(SASRec(20, d=8, max_len=10).eval(), 10)
    s = torch.tensor([[0, 0, 0, 1, 2, 3, 4, 5, 6, 7]])
    assert not set(m(s)[0][0].tolist()) & set(range(8))


def test_als_beats_popularity_on_block_structure():
    r = np.random.default_rng(0)
    hist = {u: list(1 + (u % 2) * 20 + r.choice(20, 8, replace=False)) for u in range(80)}
    ix, U, V = als(hist, 40, d=4, reg=1.0, alpha=5.0, iters=5)
    s = U @ V.T
    good = np.mean([s[ix[u], 1 + (u % 2) * 20: 21 + (u % 2) * 20].mean() for u in hist])
    bad = np.mean([s[ix[u], 1 + (1 - u % 2) * 20: 21 + (1 - u % 2) * 20].mean() for u in hist])
    assert good > 10 * abs(bad)


def test_popularity_window_and_windows():
    items, t = np.array([1, 1, 2]), np.array([0, 0, 10 * 86400])
    assert popularity(items, t, 2).tolist() == [0, 2, 1]
    assert popularity(items, t, 2, window_days=5).tolist() == [0, 0, 1]
    w = windows({1: [1, 2, 3, 4, 5]}, 3)
    assert w.tolist() == [[2, 3, 4, 5], [0, 0, 1, 2]]
