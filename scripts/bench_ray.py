"""Does Ray help on one 4-core machine? Tune, Train and Data against plain alternatives."""
import argparse
import json
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pc
import torch

from rcr.data import RESULTS, download, eval_cases, load_movielens, save_json
from rcr.recsys import SASRec, train_sasrec, windows

CFG = [{"d": 64, "layers": 1, "lr": lr, "epochs": 2, "dropout": 0.2} for lr in (5e-4, 1e-3, 2e-3, 4e-3)]
UF = ["user_feature_0", "user_feature_1", "item_id", "position"]


def fit(cfg, hist, n, threads):
    torch.set_num_threads(threads)
    m = train_sasrec(hist, n, **cfg)
    return float(sum(p.detach().abs().sum() for p in m.parameters()))


def timed(fn, *a):
    t = time.perf_counter()
    r = fn(*a)
    return time.perf_counter() - t, r


def ray_fit(cfg, hist=None, n=None):
    from ray import tune
    tune.report({"x": fit(cfg["cfg"], hist, n, 1)})


def tune_case(hist, n, reps):
    from ray import tune

    def sequential():
        return [fit(c, hist, n, 4) for c in CFG]

    def pool():
        with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as ex:
            return list(ex.map(fit, CFG, [hist] * 4, [n] * 4, [1] * 4))

    def ray_tune():
        g = tune.Tuner(tune.with_parameters(ray_fit, hist=hist, n=n), param_space={"cfg": tune.grid_search(CFG)}).fit()
        assert not g.errors, g.errors
        return [r.metrics["x"] for r in g]
    return repeat({"one process, 4 threads, sequential trials": sequential,
                   "4 processes from the standard library": pool, "Ray Tune, 4 trials at once": ray_tune}, reps)


def repeat(fns, reps):
    out = {k: [] for k in fns}
    for r in range(reps):
        ks = list(fns)
        for k in ks[r % len(ks):] + ks[:r % len(ks)]:
            s, _ = timed(fns[k])
            out[k].append(s)
            print(k, round(s, 2), flush=True)
    return {k: {"seconds": v, "median": float(np.median(v))} for k, v in out.items()}


def step_loop(model, data, batch, rank=0, world=1, steps=60):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    order = torch.from_numpy(np.random.default_rng(0).permutation(len(data)))
    model.train()
    t = time.perf_counter()
    for s in range(steps):
        i = order[s * batch:(s + 1) * batch][rank::world]
        x = data[i]
        m = (x[:, 1:] != 0) & (x[:, :-1] != 0)
        loss = torch.nn.functional.cross_entropy(model(x[:, :-1])[m], x[:, 1:][m])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return time.perf_counter() - t


class AllScores(torch.nn.Module):
    """Goes through forward() so that DDP synchronises gradients."""
    def __init__(self, n):
        super().__init__()
        self.m = SASRec(n, layers=1)

    def forward(self, x):
        return self.m.hidden(x) @ self.m.item.weight.T + self.m.bias


def train_loop(cfg):
    import ray.train
    import ray.train.torch as rt
    torch.set_num_threads(cfg["threads"])
    c = ray.train.get_context()
    model = rt.prepare_model(AllScores(cfg["n"]))
    s = step_loop(model, torch.from_numpy(cfg["data"]), cfg["batch"], c.get_world_rank(), c.get_world_size())
    if c.get_world_rank() == 0:   # Ray Train only returns metrics reported with a checkpoint
        Path(cfg["out"]).write_text(str(s))


def train_case(hist, n, reps):
    from ray.train import RunConfig, ScalingConfig
    from ray.train.torch import TorchConfig, TorchTrainer
    data, loops = windows(hist, 50), []

    def single():
        torch.set_num_threads(4)
        torch.manual_seed(0)
        loops.append(("single", step_loop(AllScores(n), torch.from_numpy(data), 128)))

    def ddp():
        out = Path("/tmp/rcr_loop_s")
        out.unlink(missing_ok=True)
        r = TorchTrainer(train_loop, train_loop_config={"n": n, "data": data, "batch": 128, "threads": 2, "out": str(out)},
                         torch_config=TorchConfig(backend="gloo"), run_config=RunConfig(storage_path="/tmp/ray_results"),
                         scaling_config=ScalingConfig(num_workers=2, resources_per_worker={"CPU": 2})).fit()
        if r.error:
            raise r.error
        loops.append(("ray", float(out.read_text())))
    out = repeat({"one process, 4 threads": single, "Ray Train, 2 DDP workers x 2 threads": ddp}, reps)
    for k, tag in zip(out, ("single", "ray"), strict=True):
        v = [s for t, s in loops if t == tag]
        out[k]["training_loop_only_seconds"], out[k]["training_loop_only_median"] = v, float(np.median(v))
    return out


def data_case(reps):
    path = Path("/tmp/rcr_men.csv")
    if not path.exists():
        part_file = path.with_suffix(".part")
        with zipfile.ZipFile(download("obd.zip")) as z, z.open("open_bandit_dataset/bts/men/men.csv") as f, \
                open(part_file, "wb") as g:
            while b := f.read(1 << 24):
                g.write(b)
        part_file.rename(path)
    cols = [*UF, "click"]
    truth = []

    def check(n, clicks):
        truth.append((int(n), int(clicks)))
        assert len(set(truth)) == 1, truth

    def with_pandas():
        g = pd.read_csv(path, usecols=cols).groupby(UF).click.agg(["size", "sum"])
        check(g["size"].sum(), g["sum"].sum())

    def with_arrow():
        t = pc.read_csv(path, convert_options=pc.ConvertOptions(include_columns=cols))
        g = t.group_by(UF).aggregate([("click", "count"), ("click", "sum")]).to_pandas()
        check(g.click_count.sum(), g.click_sum.sum())

    def with_ray():
        import ray

        def part(b):
            return b.groupby(UF, as_index=False).click.agg(["size", "sum"])
        ds = ray.data.read_csv(str(path), override_num_blocks=16,
                               convert_options=pc.ConvertOptions(include_columns=cols))
        g = ds.map_batches(part, batch_format="pandas", batch_size=None).to_pandas().groupby(UF)[["size", "sum"]].sum()
        check(g["size"].sum(), g["sum"].sum())
    out = repeat({"pandas, one thread": with_pandas, "pyarrow, one process": with_arrow, "Ray Data": with_ray}, reps)
    path.unlink()
    return {**out, "rows": truth[0][0], "csv": "bts/men, 1.33 GB uncompressed"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cases", nargs="+", default=["data", "train", "tune"])
    a = ap.parse_args()
    import ray
    env = {"PYTHONPATH": os.path.abspath("src") + ":" + os.path.abspath("scripts")}
    up, _ = timed(lambda: ray.init(num_cpus=4, object_store_memory=1_200_000_000, include_dashboard=False,
                                   log_to_driver=False, runtime_env={"env_vars": env}))
    old = RESULTS / "ray_benchmark.json"      # parts can be run one at a time, each with a fresh Ray
    out = json.loads(old.read_text()) if old.exists() and len(a.cases) < 3 else {}
    out |= {"ray": ray.__version__, "ray_startup_s": up, "criterion": "Ray median <= 0.8 x best single-process median"}
    hist, _, info = eval_cases(load_movielens(), "train", "val")
    n = info["n_items"]
    fns = {"data": lambda: data_case(a.repeats), "train": lambda: train_case(hist, n, a.repeats),
           "tune": lambda: tune_case(hist, n, a.repeats)}
    for c in a.cases:
        d = fns[c]()
        ray_s = next(v["median"] for k, v in d.items() if k.startswith("Ray"))
        best = min(v["median"] for k, v in d.items() if isinstance(v, dict) and not k.startswith("Ray"))
        d["ray_over_best_simple"], d["ray_helps_against_best_simple"] = ray_s / best, ray_s <= 0.8 * best
        # the written criterion says single process; the process pool is an extra, harder comparison
        one = min(v["median"] for k, v in d.items() if isinstance(v, dict) and "one" in k)
        d["ray_over_best_single_process"], d["criterion_A3_ray_helps"] = ray_s / one, ray_s <= 0.8 * one
        out[c] = d
        save_json("ray_benchmark.json", out)
        print(c, d["ray_over_best_simple"], flush=True)


if __name__ == "__main__":
    main()
