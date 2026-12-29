"""PPO for causal language models, written out in plain PyTorch.

Conventions follow the standard actor-critic form: tensors are (batch, time) over response
tokens, `mask` is 1 on real response tokens. All means are masked means.
"""
import torch


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp(min=1)


def gae(rewards, values, mask, gamma=1.0, lam=0.95):
    """Generalised advantage estimation, episodes end at the last unmasked token.

    delta_t = r_t + gamma V_{t+1} - V_t,  A_t = delta_t + gamma lam A_{t+1},  V_T = 0.
    """
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(B, dtype=rewards.dtype, device=rewards.device)
    nxt = torch.zeros_like(last)
    for t in reversed(range(T)):
        m = mask[:, t]
        delta = rewards[:, t] + gamma * nxt - values[:, t]
        last = (delta + gamma * lam * last) * m
        adv[:, t] = last
        nxt = values[:, t] * m
    return adv, adv + values * mask


def normalize(adv, mask, eps=1e-8):
    m = masked_mean(adv, mask)
    v = ((adv - m) ** 2 * mask).sum() / mask.sum().clamp(min=1)
    return (adv - m) / (v.sqrt() + eps) * mask


def ppo_loss(logp, old_logp, adv, values, old_values, returns, entropy, mask, clip=0.2, vclip=0.2,
             vcoef=0.5, ecoef=0.0):
    """Clipped surrogate + clipped value loss - entropy bonus."""
    ratio = (logp - old_logp).exp()
    policy = -masked_mean(torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv), mask)
    err = (values - returns) ** 2
    if vclip is not None:
        clipped = old_values + (values - old_values).clamp(-vclip, vclip)
        err = torch.max(err, (clipped - returns) ** 2)
    value = 0.5 * masked_mean(err, mask)
    ent = masked_mean(entropy, mask)
    with torch.no_grad():
        lr = logp - old_logp
        stats = {"kl": masked_mean(ratio - 1 - lr, mask).item(),
                 "clip_frac": masked_mean(((ratio - 1).abs() > clip).to(adv.dtype), mask).item(),
                 "policy": policy.item(), "value": value.item(), "entropy": ent.item()}
    return policy + vcoef * value - ecoef * ent, stats
