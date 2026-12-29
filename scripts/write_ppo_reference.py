"""Store TorchRL outputs on fixed tensors so that light CI can check PPO without TorchRL."""
import json
import sys
from pathlib import Path

import torch
import torchrl

sys.path.insert(0, "tests")
from test_ppo_reference import FIX, fixed, ours, torchrl_reference

torch.set_default_dtype(torch.float64)
cases, worst = [], 0.0
for seed in (0, 1, 2):
    for vclip in (0.2, None):
        d = fixed(seed)
        ref, mine = torchrl_reference(d, vclip=vclip), ours(d, vclip=vclip)
        worst = max(worst, max((ref[k] - mine[k]).abs().max().item() for k in ref))
        cases.append({"seed": seed, "vclip": vclip, "inputs": {k: v.tolist() for k, v in d.items()},
                      "torchrl": {k: v.tolist() for k, v in ref.items()}})
FIX.write_text(json.dumps({"torchrl": torchrl.__version__, "torch": torch.__version__, "cases": cases}))
Path("results/ppo_reference_check.json").write_text(json.dumps({
    "torchrl": torchrl.__version__, "cases": len(cases), "tolerance": 1e-8,
    "max_abs_difference_over_adv_returns_loss_gradients": worst}, indent=1))
print("max abs difference", worst)
