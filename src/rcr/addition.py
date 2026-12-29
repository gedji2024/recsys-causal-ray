"""Two-digit addition with a verifiable reward, on a tiny pretrained language model."""
import numpy as np
import torch

MODEL = "EleutherAI/pythia-14m"
REVISION = "cf967c0a9a04383db6f7b1108d86b2962634b4ac"  # Apache-2.0
MAX_NEW = 8


class Task:
    """Prompts look like ' 4 7 + 3 5 =' and answers like ' 8 2' + end-of-text. One token per digit."""
    def __init__(self, tok, seed=1234):
        self.digit = [self._one(tok, f" {d}") for d in range(10)]
        self.plus, self.eq, self.eos = self._one(tok, " +"), self._one(tok, " ="), tok.eos_token_id
        self.back = {t: str(d) for d, t in enumerate(self.digit)}
        pairs = np.array([(a, b) for a in range(100) for b in range(100)])
        pairs = pairs[np.random.default_rng(seed).permutation(len(pairs))]
        # disjoint (a, b) pairs; b + a may still appear in training for a held-out a + b
        self.splits = {"warm": pairs[:1500], "pool": pairs[1500:8500], "val": pairs[8500:9000],
                       "test": pairs[9000:]}

    @staticmethod
    def _one(tok, s):
        ids = tok(s).input_ids
        assert len(ids) == 1, (s, ids)
        return ids[0]

    def prompts(self, ab):
        d = self.digit
        return torch.tensor([[d[a // 10], d[a % 10], self.plus, d[b // 10], d[b % 10], self.eq]
                             for a, b in ab.tolist()])

    def answers(self, ab):
        """Gold response tokens padded with end-of-text, and the loss mask."""
        rows = [[self.digit[int(c)] for c in str(a + b)] + [self.eos] for a, b in ab.tolist()]
        L = max(map(len, rows))
        return (torch.tensor([r + [self.eos] * (L - len(r)) for r in rows]),
                torch.tensor([[1.0] * len(r) + [0.0] * (L - len(r)) for r in rows]))

    def decode(self, row):
        """Text before end-of-text, and whether end-of-text was produced. '?' is a non-digit token."""
        out = []
        for t in row:
            if t == self.eos:
                return "".join(out), True
            out.append(self.back.get(t, "?"))
        return "".join(out), False

    def reward(self, ab, resp, kind):
        """strict: exactly the sum, then stop. lax: the sum appears somewhere (deliberately gameable)."""
        r = []
        for (a, b), row in zip(ab.tolist(), resp.tolist()):
            s, ended = self.decode(row)
            g = str(a + b)
            r.append(float(s == g and ended) if kind == "strict" else float(g in s))
        return torch.tensor(r)


def no_carry_rule(ab):
    """Simple rule: add each column and forget the carry."""
    a, b = ab[:, 0], ab[:, 1]
    guess = 10 * ((a // 10 + b // 10) % 10) + (a % 10 + b % 10) % 10
    return float((guess == a + b).mean())


@torch.no_grad()
def generate(lm, prompts, eos, max_new=MAX_NEW, sample=True, gen=None):
    """Returns responses, log-probs of the sampled tokens and mask (1 up to and including eos)."""
    out = lm.base_model(prompts, use_cache=True)
    alive = torch.ones(len(prompts))
    toks, lps, masks = [], [], []
    for _ in range(max_new):
        lp = lm.get_output_embeddings()(out.last_hidden_state[:, -1]).log_softmax(-1)
        t = torch.multinomial(lp.exp(), 1, generator=gen)[:, 0] if sample else lp.argmax(-1)
        t = torch.where(alive > 0, t, torch.full_like(t, eos))
        toks.append(t)
        lps.append(lp.gather(1, t[:, None])[:, 0] * alive)
        masks.append(alive.clone())
        alive = alive * (t != eos)
        if alive.sum() == 0:
            break
        out = lm.base_model(t[:, None], past_key_values=out.past_key_values, use_cache=True)
    return torch.stack(toks, 1), torch.stack(lps, 1), torch.stack(masks, 1)


def response_states(lm, prompts, resp):
    """Hidden states that predict each response token."""
    h = lm.base_model(torch.cat([prompts, resp[:, :-1]], 1), use_cache=False).last_hidden_state
    return h[:, prompts.shape[1] - 1:]


def sft_loss(lm, prompts, resp, mask):
    lp = lm.get_output_embeddings()(response_states(lm, prompts, resp)).log_softmax(-1)
    return -(lp.gather(-1, resp[..., None])[..., 0] * mask).sum() / mask.sum()


def evaluate(lm, task, ab, kinds=("strict", "lax")):
    lm.eval()
    resp, _, mask = generate(lm, task.prompts(ab), task.eos, sample=False)
    out = {k: task.reward(ab, resp, k).mean().item() for k in kinds}
    out["mean_length"] = mask.sum(1).mean().item()
    out["samples"] = [f"{a}+{b}={task.decode(r)[0]}" for (a, b), r in zip(ab[:8].tolist(), resp[:8].tolist())]
    return out
