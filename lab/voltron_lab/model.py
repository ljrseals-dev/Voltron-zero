"""Small byte-level decoder-only transformer whose linear layers are pluggable
(dense or HybridLinear)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hybrid import HybridLinear, make_linear

VOCAB = 256  # raw bytes: no tokenizer download, any text works


@dataclass
class Config:
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 192
    ctx: int = 128
    linear: str = "dense"  # "dense" | "hybrid"
    rank: int = 16
    density: float = 0.02
    n_terms: int = 4
    extra: dict = field(default_factory=dict)

    def lin_kw(self):
        return dict(rank=self.rank, density=self.density, n_terms=self.n_terms) if self.linear == "hybrid" else {}


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        d, kw = c.d_model, c.lin_kw()
        self.n_head = c.n_head
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = make_linear(c.linear, d, 3 * d, **kw)
        self.proj = make_linear(c.linear, d, d, **kw)
        self.up = make_linear(c.linear, d, 4 * d, **kw)
        self.down = make_linear(c.linear, 4 * d, d, **kw)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        sh = lambda t: t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(sh(q), sh(k), sh(v), is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(VOCAB, c.d_model)
        self.pos = nn.Embedding(c.ctx, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, VOCAB, bias=False)
        self.head.weight = self.tok.weight  # tied
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear) or isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, VOCAB), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new=200, temperature=0.8, top_k=40):
        for _ in range(max_new):
            logits, _ = self(idx[:, -self.c.ctx:])
            logits = logits[:, -1] / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
        return idx

    # ---- honest storage accounting --------------------------------------
    def storage_report(self) -> dict:
        lin_stored = lin_dense = 0
        for m in self.modules():
            if isinstance(m, HybridLinear):
                lin_stored += m.stored_params(); lin_dense += m.dense_params()
            elif isinstance(m, nn.Linear) and m is not self.head:
                lin_stored += m.weight.numel(); lin_dense += m.weight.numel()
        total = sum(p.numel() for p in self.parameters())
        # non-block params (embeddings, norms) are identical in both variants
        non_block = total - sum(p.numel() for b in self.blocks for p in b.parameters())
        ln = sum(p.numel() for b in self.blocks for n, p in b.named_parameters() if "ln" in n)
        return {
            "linear_stored_params": lin_stored,
            "linear_dense_equiv_params": lin_dense,
            "linear_storage_ratio": lin_stored / lin_dense,
            "model_stored_params": lin_stored + non_block + ln,
            "trainable_params": total,
            "config": asdict(self.c),
        }
