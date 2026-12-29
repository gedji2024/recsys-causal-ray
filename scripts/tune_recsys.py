"""Hyper-parameter search with Ray Tune. Uses validation data only; the test period is not read."""
import argparse
import os

import numpy as np
import ray
import torch
from ray import tune

from rcr.data import eval_cases, load_movielens, save_json
from rcr.metrics import rank_metrics
from rcr.recsys import als, popularity, score_sasrec, train_sasrec


def sas_trial(cfg, hist=None, cases=None, n_items=None):
    torch.set_num_threads(1)

    def cb(epoch, model, loss):
        m = rank_metrics(score_sasrec(model, cases), cases)
        tune.report({"ndcg10": m["ndcg@10"].mean(), "recall20": m["recall@20"].mean(),
                     "epoch": epoch, "loss": loss})
    train_sasrec(hist, n_items, on_epoch=cb, **cfg)


def als_trial(cfg, hist=None, cases=None, n_items=None):
    ix, U, V = als(hist, n_items, **cfg)
    m = rank_metrics(U[[ix[u] for u, _, _ in cases]] @ V.T, cases)
    tune.report({"ndcg10": m["ndcg@10"].mean(), "recall20": m["recall@20"].mean(), "epoch": 1})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    split = load_movielens()
    hist, cases, info = eval_cases(split, "train", "val")
    n = info["n_items"]
    env = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    env["PYTHONPATH"] = os.path.abspath("src")
    ray.init(num_cpus=4, object_store_memory=500_000_000, include_dashboard=False,
             runtime_env={"env_vars": env}, log_to_driver=False)
    spaces = {
        "als": (als_trial, {"d": tune.choice([32, 64, 96]), "reg": tune.loguniform(1, 200),
                            "alpha": tune.loguniform(0.5, 40), "iters": tune.choice([5, 8, 12])}),
        "sasrec": (sas_trial, {"d": tune.choice([48, 64, 96]), "layers": tune.choice([1, 2]),
                               "dropout": tune.choice([0.1, 0.2, 0.35, 0.5]),
                               "lr": tune.loguniform(3e-4, 4e-3), "wd": tune.choice([0.0, 0.01, 0.1]),
                               "epochs": a.epochs}),
    }
    out = {"validation": info, "trials_per_family": a.trials, "ray": ray.__version__}
    _, fi, ft = split.part("train")
    known = {int(x): k + 1 for k, x in enumerate(np.unique(fi))}
    items = np.array([known[int(i)] for i in fi])
    out["popularity"] = []
    for w in (None, 7, 30, 90):
        s = np.tile(popularity(items, ft, n, w), (len(cases), 1))
        out["popularity"].append({"window_days": w, "ndcg10": rank_metrics(s, cases)["ndcg@10"].mean()})
    for name, (fn, space) in spaces.items():
        tuner = tune.Tuner(
            tune.with_parameters(fn, hist=hist, cases=cases, n_items=n), param_space=space,
            tune_config=tune.TuneConfig(num_samples=a.trials, metric="ndcg10", mode="max",
                                        search_alg=tune.search.BasicVariantGenerator(random_state=0)))
        grid = tuner.fit()
        rows = []
        for r in grid:
            if r.error:
                rows.append({"config": r.config, "error": str(r.error)[:300]})
                continue
            h = r.metrics_dataframe
            b = h.loc[h.ndcg10.idxmax()]
            rows.append({"config": r.config, "best_epoch": int(b.epoch), "ndcg10": float(b.ndcg10),
                         "recall20": float(b.recall20), "curve": h.ndcg10.round(5).tolist()})
        rows.sort(key=lambda x: -x.get("ndcg10", -1))
        out[name] = rows
        save_json("rec_tuning.json", out)
        print(name, rows[0], flush=True)


if __name__ == "__main__":
    main()
