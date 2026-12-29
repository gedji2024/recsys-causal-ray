"""Check the PPO arithmetic against TorchRL and against a hand-computed example."""
import json
from pathlib import Path

import pytest
import torch

from rcr.ppo import gae, ppo_loss

FIX = Path(__file__).parent / "ppo_reference.json"


@pytest.fixture(autouse=True)
def double_precision():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def fixed(seed=0, B=4, T=6):
    g = torch.Generator().manual_seed(seed)
    def r(*s):
        return torch.randn(*s, generator=g, dtype=torch.float64)
    logits, old_logits = r(B, T, 5), r(B, T, 5)
    act = torch.randint(0, 5, (B, T), generator=g)
    return dict(logits=logits, old_logits=logits + 0.3 * old_logits, act=act, rew=r(B, T), val=r(B, T),
                old_val=r(B, T))


def ours(d, gamma=0.97, lam=0.9, vclip=0.2):
    mask = torch.ones_like(d["rew"])
    adv, ret = gae(d["rew"], d["old_val"], mask, gamma, lam)
    logits = d["logits"].clone().requires_grad_()
    val = d["val"].clone().requires_grad_()
    lp = logits.log_softmax(-1)
    ent = -(lp.exp() * lp).sum(-1)
    old = d["old_logits"].log_softmax(-1).gather(-1, d["act"][..., None])[..., 0]
    loss, _ = ppo_loss(lp.gather(-1, d["act"][..., None])[..., 0], old, adv, val, d["old_val"], ret, ent,
                       mask, vclip=vclip, vcoef=0.5, ecoef=0.01)
    loss.backward()
    return dict(adv=adv, ret=ret, loss=loss.detach(), g_logits=logits.grad, g_val=val.grad)


def torchrl_reference(d, gamma=0.97, lam=0.9, vclip=0.2):
    from tensordict import TensorDict
    from tensordict.nn import (
        ProbabilisticTensorDictModule,
        ProbabilisticTensorDictSequential,
        TensorDictModule,
    )
    from torchrl.objectives import ClipPPOLoss
    from torchrl.objectives.value.functional import generalized_advantage_estimate

    B, T = d["rew"].shape
    nxt = torch.cat([d["old_val"][:, 1:], torch.zeros(B, 1)], 1)
    done = torch.zeros(B, T, 1, dtype=torch.bool)
    done[:, -1] = True
    adv, ret = generalized_advantage_estimate(gamma, lam, d["old_val"][..., None], nxt[..., None],
                                              d["rew"][..., None], done, done)

    class Par(torch.nn.Module):
        def __init__(self, x):
            super().__init__()
            self.p = torch.nn.Parameter(x.clone())

        def forward(self, _):
            return self.p
    actor = ProbabilisticTensorDictSequential(
        TensorDictModule(Par(d["logits"]), ["obs"], ["logits"]),
        ProbabilisticTensorDictModule(["logits"], ["action"], distribution_class=torch.distributions.Categorical,
                                      return_log_prob=True))
    critic = TensorDictModule(Par(d["val"][..., None]), ["obs"], ["state_value"])
    # our value loss is 0.5 * squared error, TorchRL's is the squared error: 0.5 * 0.5 = 0.25
    lossm = ClipPPOLoss(actor, critic, clip_epsilon=0.2, entropy_bonus=True, entropy_coeff=0.01,
                        critic_coeff=0.25, loss_critic_type="l2", normalize_advantage=False,
                        clip_value=vclip)
    key = lossm.tensor_keys.sample_log_prob
    old = d["old_logits"].log_softmax(-1).gather(-1, d["act"][..., None])[..., 0]
    td = TensorDict({"obs": torch.zeros(B, T, 1), "action": d["act"], key: old, "advantage": adv,
                     "value_target": ret, "state_value": d["old_val"][..., None]}, [B, T])
    out = lossm(td)
    pol, ent, cri = out["loss_objective"], out["loss_entropy"], out["loss_critic"]
    (pol + ent + cri).backward()
    ga = [p.grad for p in lossm.actor_network_params.flatten_keys().values() if p.grad is not None]
    gc = [p.grad for p in lossm.critic_network_params.flatten_keys().values() if p.grad is not None]
    return dict(adv=adv[..., 0], ret=ret[..., 0], loss=(pol + ent + cri).detach(), g_logits=ga[0],
                g_val=gc[0][..., 0])


@pytest.mark.reference
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("vclip", [0.2, None])
def test_against_torchrl(seed, vclip):
    pytest.importorskip("torchrl")
    d = fixed(seed)
    a, b = ours(d, vclip=vclip), torchrl_reference(d, vclip=vclip)
    for k in a:
        assert torch.allclose(a[k], b[k], rtol=0, atol=1e-8), k


def test_against_stored_torchrl_values():
    """Same check without TorchRL installed: values were written by scripts/write_ppo_reference.py."""
    ref = json.loads(FIX.read_text())
    for case in ref["cases"]:
        d = {k: torch.tensor(v, dtype=torch.long if k == "act" else torch.float64)
             for k, v in case["inputs"].items()}
        a = ours(d, vclip=case["vclip"])
        for k, v in case["torchrl"].items():
            assert torch.allclose(a[k], torch.tensor(v), rtol=0, atol=1e-8), k


def test_gae_by_hand():
    # gamma=0.5, lam=0.5. t=1: delta = 2 - 1 = 1. t=0: delta = 0 + 0.5*1 - 0.5 = 0, A = 0 + 0.25*1.
    adv, ret = gae(torch.tensor([[0.0, 2.0, 9.0]]), torch.tensor([[0.5, 1.0, 9.0]]),
                   torch.tensor([[1.0, 1.0, 0.0]]), 0.5, 0.5)
    assert torch.allclose(adv, torch.tensor([[0.25, 1.0, 0.0]]))
    assert torch.allclose(ret, torch.tensor([[0.75, 2.0, 0.0]]))


def test_clip_by_hand():
    # ratio 1.5, adv +1 -> clipped to 1.2. ratio 0.5, adv -1 -> clipped to -0.8. Mean = 0.2.
    lp = torch.log(torch.tensor([[1.5, 0.5]])).requires_grad_()
    z, one = torch.zeros(1, 2), torch.ones(1, 2)
    loss, st = ppo_loss(lp, z, torch.tensor([[1.0, -1.0]]), z, z, z, z, one)
    loss.backward()
    assert abs(loss.item() + 0.2) < 1e-12
    assert torch.equal(lp.grad, torch.zeros(1, 2))   # both terms are clipped, so no gradient
    assert st["clip_frac"] == 1.0


def test_padding_has_no_effect():
    d = fixed(3)
    m = torch.ones_like(d["rew"])
    m[:, 4:] = 0
    a1, r1 = gae(d["rew"], d["old_val"], m)
    d["rew"][:, 4:] = 99
    d["old_val"][:, 4:] = -99
    a2, r2 = gae(d["rew"], d["old_val"], m)
    assert torch.equal(a1, a2) and torch.equal(r1, r2)
