"""Off-policy value estimators. Each returns per-row scores whose mean is the estimate."""
import numpy as np

Z = 1.959963984540054


def summarize(psi):
    psi = np.asarray(psi, float)
    return float(psi.mean()), float(psi.std(ddof=1) / np.sqrt(len(psi)))


def ipw(r, w):
    return w * r


def snipw(r, w):
    """Self-normalised IPW, linearised so that the row scores carry its first-order variance."""
    v = (w * r).sum() / w.sum()
    return v + w * (r - v) / w.mean()


def dr(r, w, mu_logged, v_model):
    """v_model: outcome model averaged over the evaluation policy, mu_logged: at the logged action."""
    return v_model + w * (r - mu_logged)


def ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum())


def overlap(w):
    w = np.asarray(w, float)
    s = np.sort(w)[::-1]
    k = max(1, len(w) // 1000)
    return {"mean_weight": float(w.mean()), "max_weight": float(s[0]), "ess": ess(w),
            "ess_fraction": ess(w) / len(w), "share_of_weight_in_top_0.1pct_rows": float(s[:k].sum() / s.sum()),
            "p99_weight": float(np.quantile(w, 0.99)), "p99.9_weight": float(np.quantile(w, 0.999))}


def msm_bounds(r, w, gamma):
    """Range of the self-normalised estimate when every weight may be wrong by a factor in
    [1/gamma, gamma] (marginal sensitivity model). For a binary reward the extremes are closed form."""
    a, b = float((w * (r == 1)).sum()), float((w * (r == 0)).sum())
    return a / gamma / (a / gamma + b * gamma), a * gamma / (a * gamma + b / gamma)
