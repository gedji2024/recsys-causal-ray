"""Popularity, implicit ALS and a small SASRec-style causal transformer."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def popularity(items, times, n_items, window_days=None):
    if window_days:
        keep = times >= times.max() - window_days * 86400
        items = items[keep]
    return np.bincount(items, minlength=n_items + 1).astype(float)


def als(hist, n_items, d=64, reg=10.0, alpha=10.0, iters=10, seed=0):
    """Implicit-feedback ALS (Hu, Koren, Volinsky 2008) with exact alternating solves."""
    users = sorted(hist)
    rows = [np.unique(hist[u]) for u in users]
    cols = [[] for _ in range(n_items + 1)]
    for r, h in enumerate(rows):
        for i in h:
            cols[i].append(r)
    cols = [np.array(c, dtype=int) for c in cols]
    rng = np.random.default_rng(seed)
    V = rng.normal(0, 0.1, (n_items + 1, d))
    V[0] = 0
    U = np.zeros((len(users), d))

    def solve(fixed, idx, out):
        G = fixed.T @ fixed + reg * np.eye(d)
        for r, ix in enumerate(idx):
            if len(ix):
                X = fixed[ix]
                out[r] = np.linalg.solve(G + alpha * X.T @ X, (1 + alpha) * X.sum(0))
            else:
                out[r] = 0

    for _ in range(iters):
        solve(V, rows, U)
        solve(U, cols, V)
    solve(V, rows, U)
    return {u: r for r, u in enumerate(users)}, U, V


class SASRec(nn.Module):
    def __init__(self, n_items, d=64, layers=2, heads=2, dropout=0.2, max_len=50):
        super().__init__()
        self.max_len = max_len
        self.item = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        nn.init.normal_(self.item.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()
        self.heads = heads
        self.blocks = nn.ModuleList(nn.ModuleDict({
            "n1": nn.LayerNorm(d), "qkv": nn.Linear(d, 3 * d), "out": nn.Linear(d, d),
            "n2": nn.LayerNorm(d), "ff": nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)),
        }) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.bias = nn.Parameter(torch.zeros(n_items + 1))
        self.register_buffer("causal", torch.tril(torch.ones(max_len, max_len, dtype=torch.bool)),
                             persistent=False)

    def hidden(self, seq):
        """seq: (B, L) left-padded with 0."""
        B, L = seq.shape
        x = self.drop(self.item(seq) + self.pos.weight[-L:])
        eye = torch.eye(L, dtype=torch.bool, device=seq.device)
        mask = (self.causal[:L, :L] & (seq != 0)[:, None, :]) | eye
        for b in self.blocks:
            q, k, v = b["qkv"](b["n1"](x)).view(B, L, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])
            x = x + self.drop(b["out"](a.transpose(1, 2).reshape(B, L, -1)))
            x = x + self.drop(b["ff"](b["n2"](x)))
        return self.norm(x)

    def forward(self, seq):
        """Scores of all items for the next interaction."""
        return self.hidden(seq)[:, -1] @ self.item.weight.T + self.bias


class TopK(nn.Module):
    """Serving graph: sequence in, best unseen items out. Exported to ONNX."""
    def __init__(self, model, k=10):
        super().__init__()
        self.model, self.k = model, k

    def forward(self, seq):
        s = self.model(seq)
        s = s.scatter(1, seq, float("-inf"))
        s = torch.cat([torch.full_like(s[:, :1], float("-inf")), s[:, 1:]], 1)
        v, i = s.topk(self.k, dim=1)
        return i, v


def pad(h, L):
    h = h[-L:]
    return [0] * (L - len(h)) + list(h)


def windows(hist, L):
    """Non-overlapping training windows of length L + 1, aligned to the end of each history."""
    out = []
    for h in hist.values():
        e = len(h)
        while e >= 2:
            out.append(pad(h[max(0, e - L - 1):e], L + 1))
            e -= L
    return np.array(out, dtype=np.int64)


def seq_loss(model, batch):
    x, y = batch[:, :-1], batch[:, 1:]
    m = (y != 0) & (x != 0)
    logits = model.hidden(x)[m] @ model.item.weight.T + model.bias
    return F.cross_entropy(logits, y[m])


def train_sasrec(hist, n_items, d=64, layers=2, dropout=0.2, lr=1e-3, wd=0.0, epochs=20, L=50,
                 batch=128, seed=0, on_epoch=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = torch.from_numpy(windows(hist, L))
    model = SASRec(n_items, d=d, layers=layers, dropout=dropout, max_len=L)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(data))
        tot = 0.0
        for s in range(0, len(order), batch):
            loss = seq_loss(model, data[order[s:s + batch]])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        if on_epoch and on_epoch(ep + 1, model, tot / max(1, len(order) // batch)):
            break
    return model


@torch.no_grad()
def score_sasrec(model, cases, batch=256):
    model.eval()
    seq = torch.tensor([pad(h, model.max_len) for _, h, _ in cases])
    return torch.cat([model(seq[s:s + batch]) for s in range(0, len(seq), batch)]).numpy()
