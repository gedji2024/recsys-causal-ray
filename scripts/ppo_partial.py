"""Summary of the PPO test runs that exist when the 5-seed plan is not complete. No verdict on incomplete arms."""
import json

from ppo_all import SEEDS, t_ci
from transformers import AutoTokenizer

from rcr.addition import MODEL, REVISION, Task, no_carry_rule
from rcr.data import RESULTS, save_json

runs = {}
for p in sorted((RESULTS / "ppo_test").glob("*.json")):
    d = json.loads(p.read_text())
    assert d["cpu_used_s"] <= 1.1 * d["cpu_budget_s"], p
    runs.setdefault(d["arm"], {})[d["seed"]] = d
arms = {a: {str(s): {"before": d["before"]["strict"], "after": d["after"]["strict"], "after_lax": d["after"]["lax"],
                     "iterations": d["iterations"], "samples": d["after"]["samples"]} for s, d in sorted(r.items())}
        for a, r in runs.items()}
s = runs["ppo_strict"]
assert sorted(s) == list(SEEDS)
gain = t_ci([s[i]["after"]["strict"] - s[i]["before"]["strict"] for i in SEEDS])
gap = t_ci([s[i]["after"]["lax"] - s[i]["after"]["strict"] for i in SEEDS])
test = Task(AutoTokenizer.from_pretrained(MODEL, revision=REVISION)).splits["test"]
save_json("ppo_partial.json", {
    "planned_runs": 5 * len(SEEDS), "finished_runs": sum(map(len, runs.values())), "arms": arms,
    "ppo_strict_before": t_ci([s[i]["before"]["strict"] for i in SEEDS]),
    "ppo_strict_after": t_ci([s[i]["after"]["strict"] for i in SEEDS]),
    "ppo_strict_gain": gain, "ppo_strict_lax_minus_strict": gap,
    "criterion_ppo_learns": bool(gain["lo"] > 0 and gain["mean"] >= 0.05),
    "criterion_ppo_strict_gaming": bool(gap["mean"] > 0.05),
    "criteria_not_evaluated": ["PPO against each supervised arm (5 paired seeds needed)", "gaming of ppo_lax over 5 seeds"],
    "rule_add_columns_forget_carry": no_carry_rule(test)})
