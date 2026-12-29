"""Open Bandit Dataset: compact cell table built from the published zip by streaming."""
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq

from rcr.data import ART, download

COLS = ["timestamp", "item_id", "position", "click", "propensity_score",
        "user_feature_0", "user_feature_1", "user_feature_2", "user_feature_3"]
UF = COLS[5:]


def prepare(campaign, policy):
    """One row per impression slot with integer-coded user features. Cached as parquet."""
    out = ART / "obd" / f"{policy}_{campaign}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    opts = pc.ConvertOptions(include_columns=COLS, column_types={c: pa.string() for c in ["timestamp", *UF]})
    parts = []
    with zipfile.ZipFile(download("obd.zip")) as z:
        with z.open(f"open_bandit_dataset/{policy}/{campaign}/{campaign}.csv") as f:
            for b in pc.open_csv(f, read_options=pc.ReadOptions(block_size=1 << 25), convert_options=opts):
                d = b.to_pandas()
                ts = pd.to_datetime(d.timestamp, format="ISO8601", utc=True).dt.tz_localize(None)
                parts.append(pd.DataFrame({
                    "sec": (ts - pd.Timestamp("2019-11-24")) / pd.Timedelta("1s"),
                    "hour": ((ts - pd.Timestamp("2019-11-24")) // pd.Timedelta("1h")).astype("int16"),
                    "item": d.item_id.astype("int16"), "pos": d.position.astype("int8"),
                    "click": d.click.astype("int8"), "p": d.propensity_score.astype("float64"),
                    # stable coding: first 8 hex digits of the published hash
                    **{f"u{k}": d[c].str.slice(0, 7).map(lambda s: int(s, 16)).astype("int32")
                       for k, c in enumerate(UF)}}))
    df = pd.concat(parts, ignore_index=True)
    pq.write_table(pa.Table.from_pandas(df), out)
    return df


def item_features(campaign):
    with zipfile.ZipFile(download("obd.zip")) as z:
        d = pd.read_csv(z.open(f"open_bandit_dataset/random/{campaign}/item_context.csv"), index_col=0)
    d = d.sort_values("item_id")
    out = {"if0": d.item_feature_0.to_numpy(float)}
    for k in (1, 2, 3):
        out[f"if{k}"] = pd.factorize(d[f"item_feature_{k}"])[0]
    return pd.DataFrame(out, index=d.item_id.to_numpy())


def encode_users(*dfs):
    """Shared dense codes so that both logs use the same categories."""
    for k in range(4):
        cats = np.unique(np.concatenate([d[f"u{k}"].unique() for d in dfs]))
        for d in dfs:
            d[f"u{k}"] = np.searchsorted(cats, d[f"u{k}"]).astype("int16")
    return dfs


def policy_at(log, sec, pos, K, lag=0.0):
    """Action probabilities (rows x K) of the adaptive policy at each requested time and position,
    read from the last propensity logged strictly before `sec - lag` for each item, then normalised
    over items. A negative lag reads the first value logged after `sec - lag` (diagnostic only).
    The policy learns from clicks, so only past values are independent of the click being weighted."""
    out = np.zeros((len(sec), K))
    s, it, ps, p = (log[c].to_numpy() for c in ("sec", "item", "pos", "p"))
    for q in (1, 2, 3):
        rows = np.flatnonzero(pos == q)
        for a in range(K):
            m = (it == a) & (ps == q)
            t, v = s[m], p[m]
            if not len(t):
                continue
            o = np.argsort(t, kind="stable")
            t, v = t[o], v[o]
            ix = np.searchsorted(t, sec[rows] - lag, side="left") - (1 if lag >= 0 else 0)
            ok = (ix >= 0) & (ix < len(t))
            out[rows[ok], a] = v[ix[ok]]
    tot = out.sum(1, keepdims=True)
    return np.divide(out, tot, out=np.full_like(out, 1 / K), where=tot > 0)
