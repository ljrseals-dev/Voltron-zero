"""HybridLinear: W = B(theta) + U V^T + S

B(theta)  equation-generated base: a sum of K separable cosine terms
          B[i,j] = sum_k a_k * cos(2*pi*(f_k*i/m + g_k*j/n) + phi_k)
          (4K parameters for an m x n matrix). Treated as an experiment /
          ablation, exactly as research/hybrid_representation.md says.
U V^T     low-rank correction (rank r)
S         sparse residual: fixed random support, trainable values

All three parts are trained jointly from scratch. The layer reports its own
parameter count so the storage ratio vs. a dense layer is measured, not claimed.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class HybridLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 16,
                 density: float = 0.02, n_terms: int = 4, bias: bool = False):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        m, n = out_features, in_features
        self.rank, self.n_terms = rank, n_terms
        std = 1.0 / math.sqrt(in_features)

        # --- equation-generated base -------------------------------------
        if n_terms > 0:
            self.amp = nn.Parameter(torch.randn(n_terms) * std * 0.5)
            self.fi = nn.Parameter(torch.rand(n_terms) * 3.0)
            self.fj = nn.Parameter(torch.rand(n_terms) * 3.0)
            self.phase = nn.Parameter(torch.rand(n_terms) * 2 * math.pi)
            self.register_buffer("gi", torch.arange(m).float() / m, persistent=False)
            self.register_buffer("gj", torch.arange(n).float() / n, persistent=False)

        # --- low-rank ----------------------------------------------------
        if rank > 0:
            self.U = nn.Parameter(torch.randn(m, rank) * math.sqrt(std / math.sqrt(rank)))
            self.V = nn.Parameter(torch.randn(n, rank) * math.sqrt(std / math.sqrt(rank)))

        # --- sparse residual ---------------------------------------------
        nnz = int(round(density * m * n))
        self.nnz = nnz
        if nnz > 0:
            idx = torch.randperm(m * n)[:nnz]
            self.register_buffer("s_idx", idx, persistent=True)
            self.s_val = nn.Parameter(torch.randn(nnz) * std)

        self.bias = nn.Parameter(torch.zeros(m)) if bias else None

    def weight(self) -> torch.Tensor:
        m, n = self.out_features, self.in_features
        W = torch.zeros(m, n, device=self.U.device if self.rank > 0 else None)
        if self.n_terms > 0:
            # (m,K) and (n,K) phases -> sum_k a_k cos(2pi(fi_k*i + fj_k*j) + phi_k)
            pi_ = 2 * math.pi * self.gi[:, None] * self.fi[None, :]
            pj_ = 2 * math.pi * self.gj[:, None] * self.fj[None, :] + self.phase[None, :]
            # cos(a+b) = cos a cos b - sin a sin b  -> two low-rank matmuls, no (m,n,K) tensor
            W = W + (torch.cos(pi_) * self.amp) @ torch.cos(pj_).T \
                  - (torch.sin(pi_) * self.amp) @ torch.sin(pj_).T
        if self.rank > 0:
            W = W + self.U @ self.V.T
        if self.nnz > 0:
            W = W.view(-1).index_add(0, self.s_idx, self.s_val).view(m, n)
        return W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(x, self.weight(), self.bias)

    def stored_params(self) -> int:
        """Parameters needed to store this layer (support indices counted as 1 param each)."""
        p = 0
        if self.n_terms > 0:
            p += 4 * self.n_terms
        if self.rank > 0:
            p += self.rank * (self.in_features + self.out_features)
        if self.nnz > 0:
            p += 2 * self.nnz  # value + index
        return p + (self.out_features if self.bias is not None else 0)

    def dense_params(self) -> int:
        return self.in_features * self.out_features + (self.out_features if self.bias is not None else 0)


def make_linear(kind: str, i: int, o: int, **kw) -> nn.Module:
    if kind == "dense":
        return nn.Linear(i, o, bias=False)
    if kind == "hybrid":
        return HybridLinear(i, o, **kw)
    raise ValueError(kind)
