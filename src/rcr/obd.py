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
                parts.append(pd.DataFrame({
                    "hour": ((pd.to_datetime(d.timestamp.str.slice(0, 13)) - pd.Timestamp("2019-11-24"))
                             // pd.Timedelta("1h")).astype("int16"),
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
