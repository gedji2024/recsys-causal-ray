"""Data access. Raw data is downloaded by the user and never committed."""
import json
import os
import platform
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(os.environ.get("RCR_DATA", "data"))
RESULTS = Path(os.environ.get("RCR_RESULTS", "results"))
ART = Path(os.environ.get("RCR_ARTIFACTS", "artifacts"))
URLS = {
    "ml-1m.zip": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
    "obd.zip": "https://research.zozo.com/data_release/open_bandit_dataset.zip",
}


def download(name):
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / name
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URLS[name], tmp)
        tmp.rename(path)
    return path


def save_json(name, obj):
    RESULTS.mkdir(parents=True, exist_ok=True)
    obj = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "python": platform.python_version(), "cpus": os.cpu_count(), **obj}
    (RESULTS / name).write_text(json.dumps(obj, indent=1, default=float))
    return obj


@dataclass
class Split:
    """Interactions as parallel arrays sorted by time. Item ids start at 1; 0 is padding."""
    user: np.ndarray
    item: np.ndarray
    time: np.ndarray
    t_val: float
    t_test: float

    def part(self, name):
        t = self.time
        m = {"train": t < self.t_val, "val": (t >= self.t_val) & (t < self.t_test),
             "trainval": t < self.t_test, "test": t >= self.t_test}[name]
        return self.user[m], self.item[m], self.time[m]


def time_split(user, item, t, q=(0.8, 0.9)):
    """One global clock for every user, so nothing from the future reaches training."""
    o = np.argsort(t, kind="stable")
    user, item, t = np.asarray(user)[o], np.asarray(item)[o], np.asarray(t)[o]
    a, b = np.quantile(t, q)
    return Split(user, item, t, a, b)


def load_movielens(min_rating=4):
    with zipfile.ZipFile(download("ml-1m.zip")) as z:
        r = pd.read_csv(z.open("ml-1m/ratings.dat"), sep="::", engine="python", names=list("uirt"))
    r = r[r.r >= min_rating]
    return time_split(r.u.to_numpy(), r.i.to_numpy(), r.t.to_numpy())


def histories(user, item):
    out = {}
    for u, i in zip(user.tolist(), item.tolist()):
        out.setdefault(u, []).append(i)
    return out


def eval_cases(split, fit, target):
    """Users with at least one positive before the cut and one known-item positive after it."""
    fu, fi, _ = split.part(fit)
    tu, ti, _ = split.part(target)
    known = np.unique(fi)
    remap = {int(x): k + 1 for k, x in enumerate(known)}
    hist = {u: [remap[i] for i in h] for u, h in histories(fu, fi).items()}
    tgt = histories(tu, ti)
    cases, cold_items, total = [], 0, 0
    for u, t in sorted(tgt.items()):
        if u not in hist:
            continue
        total += len(t)
        k = sorted({remap[i] for i in t if i in remap} - set(hist[u]))
        cold_items += sum(i not in remap for i in t)
        if k:
            cases.append((u, hist[u], k))
    info = {"n_items": len(known), "eval_users": len(cases), "target_users_all": len(tgt),
            "targets_total": total, "targets_on_unknown_items": cold_items}
    return hist, cases, info
