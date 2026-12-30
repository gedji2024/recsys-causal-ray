"""One arm, one seed: warm start by supervised learning, then a fixed CPU-time budget for the arm.

Arms: ppo_strict, ppo_lax (gameable reward), sft_gold (labels for the whole pool), sft_warm (only the
labels of the warm start), best_of (supervised on own samples that the verifier accepts).
"""
import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rcr import addition as A
from rcr.data import ART, RESULTS
from rcr.ppo import gae, normalize, ppo_loss


def load(seed):
    tok = AutoTokenizer.from_pretrained(A.MODEL, revision=A.REVISION)
    lm = AutoModelForCausalLM.from_pretrained(A.MODEL, revision=A.REVISION, dtype=torch.float32)
    torch.manual_seed(seed)
    return A.Task(tok), lm


def warm_start(seed, steps, lr=5e-4, batch=128):
    """Same warm start for every arm of a seed. Cached."""
    path = ART / "ppo" / f"warm_{seed}_{steps}.pt"
    task, lm = load(seed)
    if path.exists():
        lm.load_state_dict(torch.load(path))
        return task, lm
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(lm.parameters(), lr=lr, weight_decay=0.01)
    ab = task.splits["warm"]
    for _ in range(steps):
        x = ab[rng.integers(0, len(ab), batch)]
        loss = A.sft_loss(lm, task.prompts(x), *task.answers(x))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        opt.step()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}")
    torch.save(lm.state_dict(), tmp)
    tmp.rename(path)
    return task, lm


def run_ppo(task, lm, budget, rng, seed, kind, lr, log, batch=256, epochs=4, minib=128, ecoef=0.003,
            target_kl=0.03, gamma=1.0, lam=0.95):
    head = torch.nn.Linear(lm.config.hidden_size, 1)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW([{"params": lm.parameters(), "lr": lr}, {"params": head.parameters(), "lr": 1e-3}],
                            weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)
    pool, it = task.splits["pool"], 0
    while time.process_time() < budget:
        ab = pool[rng.integers(0, len(pool), batch)]
        p = task.prompts(ab)
        lm.eval()
        resp, old_lp, mask = A.generate(lm, p, task.eos, gen=gen)
        score = task.reward(ab, resp, kind)
        rew = torch.zeros_like(old_lp)
        rew[torch.arange(batch), mask.sum(1).long() - 1] = score   # reward on the last real token
        with torch.no_grad():
            old_v = head(A.response_states(lm, p, resp))[..., 0] * mask
        adv, ret = gae(rew, old_v, mask, gamma, lam)
        adv = normalize(adv, mask)
        stop, stats = False, {}
        for _ in range(epochs):
            order = torch.from_numpy(rng.permutation(batch))
            for s in range(0, batch, minib):
                i = order[s:s + minib]
                h = A.response_states(lm, p[i], resp[i])
                lp = lm.get_output_embeddings()(h).log_softmax(-1)
                ent = -(lp.exp() * lp).sum(-1)
                loss, stats = ppo_loss(lp.gather(-1, resp[i][..., None])[..., 0], old_lp[i], adv[i],
                                       head(h)[..., 0], old_v[i], ret[i], ent, mask[i], ecoef=ecoef)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
                opt.step()
                if stats["kl"] > target_kl:
                    stop = True
                    break
            if stop:
                break
        it += 1
        log(it, {"train_reward": score.mean().item(), **stats})
    return it


def run_sft(task, lm, budget, rng, seed, source, lr, log, batch=128):
    opt = torch.optim.AdamW(lm.parameters(), lr=lr, weight_decay=0.01)
    gen = torch.Generator().manual_seed(seed)
    ab_all, it = task.splits["warm" if source == "warm" else "pool"], 0
    while time.process_time() < budget:
        if source == "best_of":
            ab = ab_all[rng.integers(0, len(ab_all), 256)]
            p = task.prompts(ab)
            y, _, m = A.generate(lm, p, task.eos, gen=gen)
            ok = task.reward(ab, y, "strict") > 0
            if ok.sum() < 8:
                continue
            p, y, m = p[ok], y[ok], m[ok]
        else:
            ab = ab_all[rng.integers(0, len(ab_all), batch)]
            p, (y, m) = task.prompts(ab), task.answers(ab)
        loss = A.sft_loss(lm, p, y, m)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        opt.step()
        it += 1
        log(it, {"loss": loss.item()})
    return it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--budget", type=float, default=240, help="CPU seconds for the arm, one thread")
    ap.add_argument("--warm-steps", type=int, default=400)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out", default="ppo_dev")
    a = ap.parse_args()
    torch.set_num_threads(1)
    task, lm = warm_start(a.seed, a.warm_steps)
    before = A.evaluate(lm, task, task.splits[a.split])
    lm = copy.deepcopy(lm)
    rng = np.random.default_rng(1000 + a.seed)
    curve, t0, every = [], time.process_time(), a.budget / 12
    spent_eval, nxt = 0.0, [every]

    def log(it, d):
        nonlocal spent_eval
        used = time.process_time() - t0 - spent_eval
        if used >= nxt[0]:
            s = time.process_time()
            v = A.evaluate(lm, task, task.splits["val"])
            curve.append({"cpu_s": round(used, 1), "iter": it, "val_strict": v["strict"], "val_lax": v["lax"],
                          "val_length": v["mean_length"], **{k: round(x, 5) for k, x in d.items()}})
            spent_eval += time.process_time() - s
            nxt[0] += every
    # monitoring adds about a second per arm and is charged to every arm alike
    end = t0 + a.budget
    if a.arm.startswith("ppo_"):
        n = run_ppo(task, lm, end, rng, a.seed, a.arm[4:], a.lr, log)
    else:
        n = run_sft(task, lm, end, rng, a.seed, {"sft_gold": "pool", "sft_warm": "warm", "best_of": "best_of"}[a.arm],
                    a.lr, log)
    res = {"arm": a.arm, "seed": a.seed, "lr": a.lr, "split": a.split, "warm_steps": a.warm_steps,
           "cpu_budget_s": a.budget, "cpu_used_s": time.process_time() - t0, "iterations": n,
           "before": before, "after": A.evaluate(lm, task, task.splits[a.split]), "curve": curve}
    # a paused machine can add the pause to the CPU clock, which would cut training short unnoticed
    if res["cpu_used_s"] > 1.1 * a.budget:
        raise SystemExit(f"CPU clock jumped: {res['cpu_used_s']:.0f} s used for a budget of {a.budget:.0f} s, run rejected")
    d = Path(RESULTS) / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.arm}_lr{a.lr:g}_s{a.seed}.json").write_text(json.dumps(res, indent=1))
    print(a.arm, a.seed, a.lr, n, "before", before["strict"], "after", res["after"]["strict"], res["after"]["lax"],
          res["after"]["mean_length"], res["after"]["samples"][:4], flush=True)


if __name__ == "__main__":
    main()
