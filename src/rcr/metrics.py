import numpy as np


def rank_metrics(scores, cases, ks=(10, 20)):
    """scores: (n_cases, n_items + 1), column 0 is padding. Returns per-user arrays."""
    s = np.array(scores, dtype=np.float64)
    s[:, 0] = -np.inf
    for r, (_, hist, _) in enumerate(cases):
        s[r, hist] = -np.inf
    kmax = max(ks)
    top = np.argpartition(-s, kmax, axis=1)[:, :kmax]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(s, top, 1), 1, kind="stable"), 1)
    disc = 1 / np.log2(np.arange(2, kmax + 2))
    out = {f"{m}@{k}": np.zeros(len(cases)) for m in ("ndcg", "recall") for k in ks}
    for r, (_, _, tgt) in enumerate(cases):
        hit = np.isin(top[r], tgt)
        for k in ks:
            out[f"ndcg@{k}"][r] = (hit[:k] * disc[:k]).sum() / disc[:min(k, len(tgt))].sum()
            out[f"recall@{k}"][r] = hit[:k].sum() / len(tgt)
    return out


def bootstrap_ci(x, n=5000, seed=0, level=0.95):
    """Percentile interval of the mean, resampling users. Pass a difference for a paired test."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = np.concatenate([x[rng.integers(0, len(x), (500, len(x)))].mean(1) for _ in range(n // 500)])
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))
