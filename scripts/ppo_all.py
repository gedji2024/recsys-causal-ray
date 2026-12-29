"""Learning-rate choice on validation (seed 100), then 5 seeds per arm scored on the test split."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import stats

from rcr.addition import MODEL, REVISION
from rcr.data import RESULTS, save_json

GRID = {"ppo_strict": (3e-5, 1e-4, 3e-4), "sft_gold": (1e-4, 3e-4, 1e-3), "sft_warm": (1e-4, 3e-4, 1e-3),
        "best_of": (1e-4, 3e-4, 1e-3)}
SEEDS, DEV_SEED, WARM = range(5), 100, 200


def job(arm, seed, lr, budget, split, out):
    path = RESULTS / out / f"{arm}_lr{lr:g}_s{seed}.json"
    if not path.exists():
        r = subprocess.run([sys.executable, "scripts/run_ppo.py", "--arm", arm, "--seed", str(seed), "--lr", str(lr),
                            "--budget", str(budget), "--split", split, "--out", out, "--warm-steps", str(WARM)],
                           env={**os.environ, "OMP_NUM_THREADS": "1", "TRANSFORMERS_VERBOSITY": "error"},
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-2000:])
    d = json.loads(path.read_text())
    print(arm, seed, lr, split, d["before"]["strict"], "->", d["after"]["strict"], "lax", d["after"]["lax"], flush=True)
    return d


def t_ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": x.mean(), "lo": x.mean() - h, "hi": x.mean() + h, "values": x.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dev-budget", type=float, default=300)
    ap.add_argument("--budget", type=float, default=600)
    ap.add_argument("--stage", choices=["dev", "final", "all"], default="all")
    a = ap.parse_args()
    with ThreadPoolExecutor(a.jobs) as ex:
        # the first job of a seed writes the shared warm start, so run one per seed first
        first = job("ppo_strict", DEV_SEED, 1e-4, a.dev_budget, "val", "ppo_dev")
        dev = [first, *ex.map(lambda z: job(z[0], DEV_SEED, z[1], a.dev_budget, "val", "ppo_dev"),
                              [(k, lr) for k, g in GRID.items() for lr in g if (k, lr) != ("ppo_strict", 1e-4)])]
        best = {k: max((d for d in dev if d["arm"] == k), key=lambda d: d["after"]["strict"])["lr"] for k in GRID}
        best["ppo_lax"] = best["ppo_strict"]
        print("chosen on validation", best, flush=True)
        if a.stage == "dev":
            return
        go = lambda z: job(z[0], z[1], best[z[0]], a.budget, "test", "ppo_test")  # noqa: E731
        res = list(ex.map(go, [("ppo_strict", s) for s in SEEDS]))
        res += list(ex.map(go, [(k, s) for s in SEEDS for k in best if k != "ppo_strict"]))
    get = {(d["arm"], d["seed"]): d for d in res}
    out = {"model": MODEL, "revision": REVISION, "cpu_budget_s": a.budget, "warm_steps": WARM,
           "chosen_lr": best, "dev": {f"{d['arm']} lr={d['lr']:g}": d["after"]["strict"] for d in dev}, "arms": {}}
    for k in best:
        ds = [get[k, s] for s in SEEDS]
        out["arms"][k] = {
            "before": t_ci([d["before"]["strict"] for d in ds]), "after": t_ci([d["after"]["strict"] for d in ds]),
            "gain": t_ci([d["after"]["strict"] - d["before"]["strict"] for d in ds]),
            "lax_minus_strict": t_ci([d["after"]["lax"] - d["after"]["strict"] for d in ds]),
            "mean_response_tokens": [d["after"]["mean_length"] for d in ds], "iterations": [d["iterations"] for d in ds]}
    s = lambda k: np.array([get[k, i]["after"]["strict"] for i in SEEDS])  # noqa: E731
    out["ppo_strict_minus"] = {k: t_ci(s("ppo_strict") - s(k)) for k in best if k != "ppo_strict"}
    from transformers import AutoTokenizer

    from rcr.addition import Task, no_carry_rule
    test = Task(AutoTokenizer.from_pretrained(MODEL, revision=REVISION)).splits["test"]
    out["rules"] = {"add columns, forget the carry": no_carry_rule(test), "calculator": 1.0}
    g = out["arms"]["ppo_strict"]["gain"]
    out["criteria"] = {"ppo_learns": g["lo"] > 0 and g["mean"] >= 0.05,
                       "ppo_beats": {k: v["lo"] > 0 for k, v in out["ppo_strict_minus"].items()},
                       "gaming": {k: v["lax_minus_strict"]["mean"] > 0.05 for k, v in out["arms"].items()
                                  if k.startswith("ppo")}}
    save_json("ppo_summary.json", out)
    print(json.dumps({k: out[k] for k in ("criteria", "rules")}, indent=1))
    for k, v in out["arms"].items():
        print(k, {m: tuple(round(v[m][q], 3) for q in ("mean", "lo", "hi")) for m in ("before", "after", "gain", "lax_minus_strict")})


if __name__ == "__main__":
    main()
