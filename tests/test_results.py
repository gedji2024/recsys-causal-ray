"""Published numbers must follow from the raw files in results/ (no dataset needed)."""
import json
from pathlib import Path

import numpy as np
import pytest

from rcr.metrics import bootstrap_ci

R = Path(__file__).parent.parent / "results"


def load(name):
    return json.loads((R / name).read_text())


def test_recommender_from_per_user_values():
    r, z = load("rec_test.json"), np.load(R / "rec_test_per_user.npz")
    for model, metrics in r["metrics"].items():
        for m, v in metrics.items():
            assert bootstrap_ci(z[f"{model}_{m}"]) == pytest.approx(tuple(v.values()), abs=1e-6)
    for base, metrics in r["paired_difference_sasrec_minus"].items():
        for m, v in metrics.items():
            assert bootstrap_ci(z[f"sasrec_{m}"].astype(float) - z[f"{base}_{m}"]) == pytest.approx(tuple(v.values()), abs=1e-6)


def test_serving_from_latencies():
    z = np.load(R / "serving_latencies_ms.npz")
    for r in load("serving_benchmark.json")["runs"]:
        x = z[f"{r['server']}_b{r['batch']}_c{r['concurrency']}_r{r['repeat']}"]
        assert len(x) == r["requests"] and r["errors"] == 0
        assert np.percentile(x, [50, 95, 99]) == pytest.approx([r["p50_ms"], r["p95_ms"], r["p99_ms"]], rel=1e-4)


def test_off_policy_verdicts():
    for s in load("ope.json")["settings"]:
        for e in s["estimators"]:
            rel, (lo, hi) = e["estimate"] / s["reference"] - 1, e["diff_ci95"]
            assert rel == pytest.approx(e["relative_error"], abs=1e-9)
            assert e["passes"] == (abs(rel) <= 0.10 and lo <= 0 <= hi)


def test_ppo_partial_runs():
    p = load("ppo_partial.json")
    runs = [json.loads(f.read_text()) for f in (R / "ppo_test").glob("*.json")]
    assert len(runs) == p["finished_runs"] and all(d["cpu_used_s"] <= 1.1 * d["cpu_budget_s"] for d in runs)
    gain = [d["after"]["strict"] - d["before"]["strict"] for d in runs if d["arm"] == "ppo_strict"]
    assert len(gain) == 5 and np.mean(gain) == pytest.approx(p["ppo_strict_gain"]["mean"])
