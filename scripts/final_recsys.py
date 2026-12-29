"""Refit the validation-selected configurations on train + validation, score the test period once."""
import json

import numpy as np
import torch

from rcr.data import ART, RESULTS, eval_cases, load_movielens, save_json
from rcr.export import export, parity, triton_repo
from rcr.metrics import bootstrap_ci, rank_metrics
from rcr.recsys import als, pad, popularity, score_sasrec, train_sasrec

SEEDS = (0, 1, 2)


def ci(x):
    return dict(zip(("mean", "lo", "hi"), bootstrap_ci(x)))


def main():
    tun = json.loads((RESULTS / "rec_tuning.json").read_text())
    split = load_movielens()
    hist, cases, info = eval_cases(split, "trainval", "test")
    n = info["n_items"]
    _, fi, ft = split.part("trainval")
    known = {int(x): k + 1 for k, x in enumerate(np.unique(fi))}
    items = np.array([known[int(i)] for i in fi])
    pop = max(tun["popularity"], key=lambda x: x["ndcg10"])
    ca, cs = tun["als"][0], tun["sasrec"][0]
    val = {"popularity": pop["ndcg10"], "als": ca["ndcg10"], "sasrec": cs["ndcg10"]}
    best_base = max(("popularity", "als"), key=val.get)
    M = {"popularity": rank_metrics(np.tile(popularity(items, ft, n, pop["window_days"]), (len(cases), 1)), cases)}
    runs = {"als": [], "sasrec": []}
    for s in SEEDS:
        ix, U, V = als(hist, n, seed=s, **ca["config"])
        runs["als"].append(rank_metrics(U[[ix[u] for u, _, _ in cases]] @ V.T, cases))
        cfg = {**cs["config"], "epochs": cs["best_epoch"]}
        model = train_sasrec(hist, n, seed=s, **cfg)
        runs["sasrec"].append(rank_metrics(score_sasrec(model, cases), cases))
        if s == 0:
            ART.mkdir(exist_ok=True)
            torch.save(model.state_dict(), ART / "sasrec.pt")
            seqs = np.array([pad(h, model.max_len) for _, h, _ in cases], dtype=np.int64)
            np.save(ART / "requests.npy", seqs)
            wrapped = export(model, ART / "model.onnx")
            same, diff = parity(wrapped, ART / "model.onnx", seqs)
            triton_repo(ART / "model.onnx", "triton_models", model.max_len)
        print("seed", s, {k: v[-1]["ndcg@10"].mean() for k, v in runs.items()}, flush=True)
    for k, v in runs.items():
        M[k] = {m: np.mean([r[m] for r in v], 0) for m in v[0]}
    out = {"test": info, "selected": {
               "popularity": pop, "als": ca, "sasrec": {k: cs[k] for k in ("config", "best_epoch")}},
           "validation_ndcg10": val, "best_baseline_on_validation": best_base, "seeds": SEEDS,
           "metrics": {k: {m: ci(x) for m, x in v.items()} for k, v in M.items()},
           "per_seed_ndcg10": {k: [float(r["ndcg@10"].mean()) for r in v] for k, v in runs.items()},
           "paired_difference_sasrec_minus": {b: {m: ci(M["sasrec"][m] - M[b][m]) for m in M["sasrec"]}
                                            for b in ("popularity", "als")},
           "onnx_parity": {"same_top10": same, "max_abs_score_diff": diff, "sequences": len(cases)}}
    hl = np.array([len(h) for _, h, _ in cases])
    out["by_history_length"] = {}
    for a, b in ((1, 20), (20, 100), (100, 10**6)):
        m = (hl >= a) & (hl < b)
        out["by_history_length"][f"{a}-{b - 1}"] = {"users": int(m.sum()), **{k: float(v["ndcg@10"][m].mean())
                                                                             for k, v in M.items()}}
    d = out["paired_difference_sasrec_minus"][best_base]["ndcg@10"]
    out["criterion_A1_sequential_better"] = d["lo"] > 0
    save_json("rec_test.json", out)
    np.savez_compressed(RESULTS / "rec_test_per_user.npz", history_length=hl,
                        **{f"{k}_{m}": x.astype("float32") for k, v in M.items() for m, x in v.items()})
    print(json.dumps({k: out[k] for k in ("metrics", "paired_difference_sasrec_minus", "criterion_A1_sequential_better",
                                          "onnx_parity", "by_history_length")}, indent=1))


if __name__ == "__main__":
    main()
