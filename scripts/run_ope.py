"""Off-policy evaluation on the Open Bandit Dataset, checked against the randomised other arm."""
import argparse
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from rcr.data import save_json
from rcr.obd import encode_users, item_features, policy_at, prepare
from rcr.ope import Z, dr, ipw, msm_bounds, overlap, snipw, summarize

warnings.filterwarnings("ignore")
FOLDS = 3
CAP = 100.0  # fixed before looking at any reference value
U = ["u0", "u1", "u2", "u3"]


def outcome_tables(df, fold, ucell, users, feats, kind):
    """Cross-fitted click model evaluated on every user cell x position x item."""
    K, n_u = len(feats), len(users)
    grid = pd.DataFrame({"uc": np.repeat(np.arange(n_u), 3 * K), "pos": np.tile(np.repeat([1, 2, 3], K), n_u),
                         "item": np.tile(np.arange(K), 3 * n_u)})
    agg = pd.DataFrame({"uc": ucell, "pos": df.pos, "item": df["item"], "f": fold, "y": df.click})
    agg = agg.groupby(["uc", "pos", "item", "f"]).y.agg(["size", "sum"]).reset_index()

    def X(d):
        x = users.iloc[d.uc].reset_index(drop=True).copy()
        x["pos"], x["item"] = d.pos.to_numpy(), d["item"].to_numpy()
        return pd.concat([x, feats.iloc[d["item"]].reset_index(drop=True)], axis=1).astype(float)
    Xg, out = X(grid), []
    for k in range(FOLDS):
        d = agg[agg.f != k]
        x = X(d)
        xx = pd.concat([x, x], ignore_index=True)
        y = np.r_[np.ones(len(d)), np.zeros(len(d))]
        wt = np.r_[d["sum"], d["size"] - d["sum"]].astype(float)
        keep = wt > 0
        if kind == "lgbm":
            m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=1,
                                   min_child_weight=20, reg_lambda=10, cat_smooth=50, n_jobs=2, verbose=-1,
                                   random_state=0)
            m.fit(xx[keep], y[keep], sample_weight=wt[keep], categorical_feature=[*U, "pos", "item"])
            p = m.predict_proba(Xg)[:, 1]
        else:
            cat = [*U, "pos", "item"]
            enc = OneHotEncoder(handle_unknown="ignore").fit(Xg[cat])
            m = LogisticRegression(C=1.0, max_iter=5000, tol=1e-9)
            m.fit(enc.transform(xx.loc[keep, cat]), y[keep], sample_weight=wt[keep])
            p = m.predict_proba(enc.transform(Xg[cat]))[:, 1]
        out.append(p.reshape(n_u, 3, K))
    return np.stack(out)


def hourly_policy(df, K):
    """Action frequencies per hour and position. Uses only the actions of that log, never its clicks."""
    H = int(df.hour.max()) + 1
    c = np.zeros((H, 3, K))
    np.add.at(c, (df.hour, df.pos - 1, df["item"]), 1)
    return c / c.sum(2, keepdims=True)


def block_boot(psi, ref, h1, h2, n=1000, seed=0):
    """Resample whole hours of both logs together; robust to dependence inside an hour."""
    H = int(max(h1.max(), h2.max())) + 1
    s1, n1 = np.bincount(h1, psi, H), np.bincount(h1, minlength=H)
    s2, n2 = np.bincount(h2, ref, H), np.bincount(h2, minlength=H)
    ix = np.random.default_rng(seed).integers(0, H, (n, H))
    d = s1[ix].sum(1) / n1[ix].sum(1) - s2[ix].sum(1) / n2[ix].sum(1)
    return np.quantile(d, [0.025, 0.975]).tolist()


def setting(name, log, ref, pi_e, p_b, p_item, feats, seed=0):
    K = len(feats)
    users = log[U].drop_duplicates().sort_values(U).reset_index(drop=True)
    key = {k: i for i, k in enumerate(users.itertuples(index=False, name=None))}
    g = log.groupby(U, sort=True).ngroup().to_numpy()
    assert g.max() + 1 == len(key)
    fold = np.random.default_rng(seed).integers(0, FOLDS, len(log))
    r = log.click.to_numpy(float)
    h, pos, a = log.hour.to_numpy(), log.pos.to_numpy() - 1, log["item"].to_numpy()
    pe = pi_e[h, pos, a]
    w = pe / p_b
    rows = {"naive (log mean)": r, "IPW": ipw(r, w), "SNIPW": snipw(r, w),
            f"IPW, weights capped at {CAP:.0f}": ipw(r, np.minimum(w, CAP))}
    if p_item is not None:
        rows["IPW, propensity = item frequency only"] = ipw(r, pe / p_item)
    diag_model = {}
    for kind, label in (("logit", "logistic"), ("lgbm", "LightGBM")):
        mu = outcome_tables(log, fold, g, users, feats, kind)
        v = np.einsum("hpa,kupa->khpu", pi_e, mu)
        vm, ml = v[fold, h, pos, g], mu[fold, g, pos, a]
        rows[f"Direct method, {label}"] = vm
        rows[f"DR, {label}"] = dr(r, w, ml, vm)
        if kind == "lgbm":
            if p_item is not None:
                rows["DR, LightGBM, wrong propensity (assumes uniform logging)"] = dr(r, pe * K, ml, vm)
        eps = 1e-12
        base = r.mean()
        ll = -(r * np.log(ml + eps) + (1 - r) * np.log(1 - ml + eps)).mean()
        diag_model[label] = {"cross_fitted_logloss": ll, "constant_logloss":
                             float(-(base * np.log(base) + (1 - base) * np.log(1 - base)))}
    if p_item is not None:
        rows["DR, constant outcome, wrong propensity (assumes uniform logging)"] = dr(r, pe * K, r.mean(), r.mean())
    rr = ref.click.to_numpy(float)
    v_ref, se_ref = summarize(rr)
    out = []
    for est, psi in rows.items():
        v, se = summarize(psi)
        d, sd = v - v_ref, float(np.hypot(se, se_ref))
        ok = abs(d / v_ref) <= 0.10 and abs(d) <= Z * sd
        out.append({"estimator": est, "estimate": v, "se": se, "relative_error": d / v_ref,
                    "diff_ci95": [d - Z * sd, d + Z * sd], "diff_ci95_hour_block": block_boot(
                        psi, rr, h, ref.hour.to_numpy()), "passes": bool(ok)})
    sens = {str(gm): msm_bounds(r, w, gm) for gm in (1.0, 1.05, 1.1, 1.25, 1.5, 2.0)}
    caps = {str(c): summarize(ipw(r, np.minimum(w, c))) for c in (1, 3, 10, 30, 100, 1000, 1e9)}
    ns, rng = {}, np.random.default_rng(1)
    for n in (10_000, 50_000, 200_000):
        e = {k: [] for k in ("IPW", "SNIPW", "DR, LightGBM")}
        for _ in range(100):
            ix = rng.integers(0, len(r), n)
            e["IPW"].append((w[ix] * r[ix]).mean())
            e["SNIPW"].append((w[ix] * r[ix]).sum() / w[ix].sum())
            e["DR, LightGBM"].append(rows["DR, LightGBM"][ix].mean())
        ns[str(n)] = {k: float(np.sqrt(np.mean((np.array(v) - v_ref) ** 2)) / v_ref) for k, v in e.items()}
    return {"setting": name, "log_rows": len(log), "reference_rows": len(ref), "reference": v_ref,
            "reference_se": se_ref, "overlap": overlap(w), "outcome_models": diag_model, "estimators": out,
            "sensitivity_gamma_bounds_snipw": sens, "cap_sweep_estimate_se": caps,
            "relative_rmse_by_subsample_size": ns}


def policy_reconstruction(rnd, bts, K):
    """Exploratory, added after the first run: which clock should index an adaptive policy?
    Values read from the future of a click can depend on that click."""
    r, v_ref = rnd.click.to_numpy(float), float(bts.click.mean())
    ix = (rnd.pos.to_numpy() - 1, rnd["item"].to_numpy())
    st = np.zeros((3, K))
    np.add.at(st, (bts.pos - 1, bts["item"]), 1)
    st /= st.sum(1, keepdims=True)
    out = {}

    def add(k, p):
        v, se = summarize(p * K * r)
        out[k] = {"estimate": v, "relative_error": v / v_ref - 1, "relative_se": se / v_ref}
    add("static average policy", st[ix])
    for lag in (3600, 600, 0, -600, -3600):
        P = policy_at(bts, rnd.sec.to_numpy(), rnd.pos.to_numpy(), K, lag)
        when = "last value before" if lag >= 0 else "first value after"
        add(f"{when} the click time {'minus' if lag >= 0 else 'plus'} {abs(lag)} s", P[np.arange(len(r)), ix[1]])
    return out


def hidden_confounding(log, K, seed=0):
    """Semi-synthetic: rows of the uniform log are kept with a probability that depends on a user
    feature and on the item, so that feature confounds item and click. Truth = uniform log mean."""
    rng = np.random.default_rng(seed)
    r = log.click.to_numpy(float)
    u, a = log.u2.to_numpy(), log["item"].to_numpy()
    cr_u = log.groupby("u2").click.mean().reindex(range(int(u.max()) + 1)).fillna(r.mean()).to_numpy()
    cr_a = log.groupby("item").click.mean().reindex(range(K)).to_numpy()
    hi_u, hi_a = cr_u[u] > np.median(cr_u[u]), cr_a[a] > np.median(cr_a)
    keep = rng.random(len(r)) < np.where(hi_u == hi_a, 0.9, 0.2)
    d = pd.DataFrame({"u": hi_u[keep], "a": a[keep], "r": r[keep]})
    truth, se_t = summarize(r)
    n_u = d.groupby("u").r.transform("size")
    p_x = d.groupby(["u", "a"]).r.transform("size") / n_u
    p_0 = d.groupby("a").r.transform("size") / len(d)
    share = pd.Series(hi_u).value_counts(normalize=True)   # user mix of the full traffic
    adj = d.u.map(share) / (n_u / len(d))
    res = {"rows_kept": int(keep.sum()), "truth_uniform_log": truth, "truth_se": se_t}
    for k, w in {"naive": np.ones(len(d)), "IPW, confounder ignored": 1 / K / p_0,
                 "IPW, confounder used": adj / K / p_x}.items():
        v, se = summarize(snipw(d.r.to_numpy(), np.asarray(w, float)))
        res[k] = {"estimate": v, "se": se, "relative_error": v / truth - 1}
    w = np.asarray(1 / K / p_0, float)
    res["gamma_needed_to_cover_truth"] = next((g for g in np.arange(1, 3.01, 0.01).round(2) if
                                               msm_bounds(d.r.to_numpy(), w, g)[0] <= truth
                                               <= msm_bounds(d.r.to_numpy(), w, g)[1]), None)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaigns", nargs="+", default=["men", "women"])
    a = ap.parse_args()
    res = {"settings": [], "policy_reconstruction_exploratory": {}, "hidden_confounding": {}}
    for c in a.campaigns:
        rnd, bts = encode_users(prepare(c, "random"), prepare(c, "bts"))
        feats = item_features(c)
        K = len(feats)
        H = 168
        uni = np.full((H, 3, K), 1 / K)
        pb = hourly_policy(bts, K)
        res["settings"].append(setting(f"{c}: Random -> BTS", rnd, bts, pb, rnd.p.to_numpy(),
                                       None, feats))
        freq = np.bincount(bts["item"], minlength=K) / len(bts)
        res["settings"].append(setting(f"{c}: BTS -> Random", bts, rnd, uni, bts.p.to_numpy(),
                                       freq[bts["item"]], feats))
        res["policy_reconstruction_exploratory"][c] = policy_reconstruction(rnd, bts, K)
        res["hidden_confounding"][c] = hidden_confounding(rnd, K)
        save_json("ope.json", res)
        for s in res["settings"][-2:]:
            print("\n", s["setting"], "reference", round(s["reference"], 6), s["overlap"])
            print(pd.DataFrame(s["estimators"]).drop(columns=["diff_ci95", "diff_ci95_hour_block"]).to_string())
        print(res["hidden_confounding"][c], flush=True)


if __name__ == "__main__":
    main()
