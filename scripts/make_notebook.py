"""Write notebooks/gpu_kaggle.ipynb. Kept as a script so that the notebook is reviewable as text."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
TRAIN = r'''%%writefile train_seq.py
"""Causal transformer next-item training. One process, or DDP through torchrun."""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

ap = argparse.ArgumentParser()
ap.add_argument("--amp", type=int, default=0)
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--batch", type=int, default=256, help="per process")
ap.add_argument("--d", type=int, default=256)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--data", default="windows.npy")
ap.add_argument("--out", required=True)
a = ap.parse_args()

world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
cuda = torch.cuda.is_available()
if world > 1:
    dist.init_process_group("nccl" if cuda else "gloo")
dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if cuda else torch.device("cpu")
if cuda:
    torch.cuda.set_device(dev)
torch.manual_seed(0)
X = torch.from_numpy(np.load(a.data)).long()
n_items = int(X.max())

class Net(nn.Module):
    def __init__(s, n, d, layers, L):
        super().__init__()
        s.item, s.pos = nn.Embedding(n + 1, d, padding_idx=0), nn.Parameter(torch.randn(L, d) * 0.02)
        nn.init.normal_(s.item.weight, std=0.02)
        b = nn.TransformerEncoderLayer(d, max(1, d // 64), 4 * d, 0.1, "gelu", batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(b, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        s.register_buffer("mask", torch.triu(torch.full((L, L), float("-inf")), 1))
    def forward(s, x, y):
        # padding is on the left: it is excluded from the loss, attention to it is allowed for simplicity
        h = s.enc(s.item(x) + s.pos, mask=s.mask)
        m = (x != 0) & (y != 0)
        return F.cross_entropy(h[m] @ s.item.weight.T, y[m])

model = Net(n_items, a.d, a.layers, X.shape[1] - 1).to(dev)
net = DDP(model, device_ids=[dev.index] if cuda else None) if world > 1 else model
opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
# T4 has no native bfloat16, so float16 with loss scaling. On CPU autocast uses bfloat16, without scaling.
dtype = torch.float16 if cuda else torch.bfloat16
scaler = torch.amp.GradScaler(dev.type, enabled=bool(a.amp) and cuda)
g = torch.Generator().manual_seed(1)
losses, t0 = [], None
for step in range(a.warmup + a.steps):
    if step == a.warmup:
        if cuda: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
    i = torch.randint(0, len(X), (a.batch * world,), generator=g)[rank::world]   # disjoint shards
    b = X[i].to(dev, non_blocking=True)
    with torch.autocast(dev.type, dtype=dtype, enabled=bool(a.amp)):
        loss = net(b[:, :-1], b[:, 1:])
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(opt); scaler.update()
    losses.append(loss.detach())
if cuda: torch.cuda.synchronize()
sec = time.perf_counter() - t0
p = torch.cat([q.detach().flatten()[:1000] for q in model.parameters()])
in_sync = True
if world > 1:
    ps = [torch.zeros_like(p) for _ in range(world)]
    dist.all_gather(ps, p)
    in_sync = all(torch.equal(ps[0], q) for q in ps)
if rank == 0:
    L = torch.stack(losses).float().cpu()
    r = dict(device=torch.cuda.get_device_name(dev) if cuda else "cpu", processes=world, amp=bool(a.amp),
             batch_per_process=a.batch, steps=a.steps, seconds=sec, sequences_per_s=a.batch * world * a.steps / sec,
             first_loss=L[:10].mean().item(), last_loss=L[-10:].mean().item(), finite=bool(torch.isfinite(L).all()),
             replicas_in_sync=in_sync, peak_gpu_mb=torch.cuda.max_memory_allocated() / 2**20 if cuda else None)
    json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps(r))
if world > 1:
    dist.destroy_process_group()
'''
cells = [
    md("""# GPU training and serving on a free Kaggle session

> **STATUS: NOT EXECUTED ON A GPU.** The CPU-testable paths of this notebook were run in tiny mode
> (`evidence/notebook_cpu_smoke.json` in the repository). There is no GPU number anywhere in this project
> until the owner runs this notebook under his own account and saves the outputs.

How to run: Kaggle > New Notebook > File > Import Notebook. Settings: Accelerator **GPU T4 x2**, Internet **On**
(Kaggle may ask to verify the account first). Then *Save Version > Save & Run All*.

What it measures: training throughput in float32 and with mixed precision, on one GPU and with
DistributedDataParallel on two, then optionally vLLM throughput. The expected direction of the results is
deliberately not written here."""),
    code("""import json, os, platform, subprocess, sys, torch
SMOKE = os.environ.get("SMOKE", "0") == "1"      # tiny CPU run used to test the code paths
RUN_VLLM = os.environ.get("RUN_VLLM", "0") == "1"   # optional: installs vLLM, several minutes
GPUS = torch.cuda.device_count()
assert GPUS or SMOKE, "No GPU: choose Accelerator > GPU T4 x2"
env = {"python": platform.python_version(), "torch": torch.__version__, "gpus": [torch.cuda.get_device_name(i) for i in range(GPUS)]}
print(env)
if GPUS: print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)"""),
    md("""## Data
MovieLens 1M, downloaded from GroupLens (research use, no redistribution). In smoke mode, synthetic sequences."""),
    code("""import io, urllib.request, zipfile, numpy as np
L = 50
if SMOKE:
    r = np.random.default_rng(0)
    start, step = r.integers(1, 200, (512, 1)), r.integers(1, 4, (512, 1))
    W = (start + step * np.arange(L + 1)) % 200 + 1
    W[:50, :20] = 0
else:
    raw = urllib.request.urlopen("https://files.grouplens.org/datasets/movielens/ml-1m.zip").read()
    txt = zipfile.ZipFile(io.BytesIO(raw)).read("ml-1m/ratings.dat").decode("latin-1")
    R = np.array([[int(v) for v in l.split("::")] for l in txt.splitlines()])
    R = R[R[:, 2] >= 4]
    R = R[np.argsort(R[:, 3], kind="stable")]
    R = R[R[:, 3] < np.quantile(R[:, 3], 0.8)]           # training period only
    ids = {v: k + 1 for k, v in enumerate(np.unique(R[:, 1]))}
    H = {}
    for u, i in zip(R[:, 0], R[:, 1]): H.setdefault(u, []).append(ids[i])
    W = []
    for h in H.values():
        e = len(h)
        while e >= 2:
            w = h[max(0, e - L - 1):e]; W.append([0] * (L + 1 - len(w)) + w); e -= L
    W = np.array(W)
np.save("windows.npy", W); print(W.shape, W.max())"""),
    md("## Training script\nOne file for every variant, so only the flags differ."),
    code(TRAIN),
    md("""## Runs
`strong` scaling keeps the global batch fixed, `weak` scaling keeps the batch per GPU fixed. Three repeats each."""),
    code("""tiny = ["--steps", "6", "--warmup", "2", "--d", "64", "--layers", "1"] if SMOKE else []
B = 16 if SMOKE else 256
def run(name, procs, amp, batch, rep):
    out = f"run_{name}_{rep}.json"
    launch = [sys.executable] if procs == 1 else [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={procs}"]
    p = subprocess.run(launch + ["train_seq.py", "--amp", str(amp), "--batch", str(batch), "--out", out] + tiny, capture_output=True, text=True)
    if p.returncode: print(p.stderr[-3000:]); raise RuntimeError(name)
    return {"name": name, "repeat": rep, **json.load(open(out))}
plan = [("1gpu_fp32", 1, 0, B), ("1gpu_amp", 1, 1, B)]
if GPUS >= 2 or SMOKE: plan += [("ddp2_amp_weak", 2, 1, B), ("ddp2_amp_strong", 2, 1, B // 2)]
else: print("Only one GPU: DDP not run")
runs = [run(*p, rep) for rep in range(1 if SMOKE else 3) for p in plan]
assert all(r["finite"] and r["replicas_in_sync"] for r in runs)
json.dump({"env": env, "smoke": SMOKE, "runs": runs}, open("gpu_results.json", "w"), indent=1)"""),
    code("""import pandas as pd
T = pd.DataFrame(runs).groupby("name", sort=False)[["sequences_per_s", "last_loss", "peak_gpu_mb"]].median()
T["vs_fp32_1gpu"] = T.sequences_per_s / T.sequences_per_s.iloc[0]
T.round(3)"""),
    md("""## Optional: vLLM serving
Set `RUN_VLLM=1` in the first code cell. TensorRT-LLM was left out: its install is heavy for a free session and its
documentation should be checked for T4 support before promising anything. This cell has **not** been executed at all,
not even on CPU. T4 needs `dtype="half"`."""),
    code("""if RUN_VLLM and GPUS:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vllm"])
    script = '''
import json, time
from vllm import LLM, SamplingParams
llm = LLM("HuggingFaceTB/SmolLM2-135M-Instruct", dtype="half", gpu_memory_utilization=0.6, max_model_len=1024)
res = []
for n in (1, 8, 64):
    prompts = [f"Write one sentence about the number {i}." for i in range(n)]
    sp = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True)
    llm.generate(prompts, sp)
    t = time.perf_counter(); o = llm.generate(prompts, sp); s = time.perf_counter() - t
    res.append({"concurrent": n, "output_tokens_per_s": sum(len(x.outputs[0].token_ids) for x in o) / s, "seconds": s})
json.dump(res, open("vllm_results.json", "w"), indent=1); print(res)
'''
    open("vllm_bench.py", "w").write(script)
    print(subprocess.run([sys.executable, "vllm_bench.py"], capture_output=True, text=True).stdout[-1500:])
else:
    print("vLLM: NOT EXECUTED")"""),
    md("""## After the run
Download `gpu_results.json` (and `vllm_results.json`), add them to `results/`, and only then change the status line at
the top. If a run fails, keep the error: it is a result too."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
for i, c in enumerate(nb.cells):
    c["id"] = f"cell-{i:02d}"
Path("notebooks").mkdir(exist_ok=True)
nbf.write(nb, "notebooks/gpu_kaggle.ipynb")
