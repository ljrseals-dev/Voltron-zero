"""Phase 2: low-rank + sparse compressibility of weight tensors.

For each 2-D weight W and rank k:  W ~= U_k S_k V_k^T + R, where R keeps the
largest-magnitude `density` fraction of the residual. Reports storage ratio
(fp32 parameters, indices counted) and reconstruction error.

  python -m voltron_lab.analyze runs/dense/model.pt            # our checkpoint
  python -m voltron_lab.analyze path/to/model.safetensors      # e.g. real Voltron
"""

from __future__ import annotations

import sys

import torch


def decompose(W: torch.Tensor, k: int, density: float):
    U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
    L = (U[:, :k] * S[:k]) @ Vh[:k]
    R = W - L
    nnz = int(density * R.numel())
    if nnz:
        thr = R.abs().flatten().kthvalue(R.numel() - nnz + 1).values
        Sp = torch.where(R.abs() >= thr, R, torch.zeros_like(R))
    else:
        Sp = torch.zeros_like(R)
    m, n = W.shape
    stored = k * (m + n) + 2 * nnz
    err = (W - L - Sp).pow(2).mean().item()
    rel = ((W - L - Sp).norm() / W.norm()).item()
    return stored / W.numel(), err, rel


def load_tensors(path: str) -> dict:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    ck = torch.load(path, map_location="cpu")
    return ck.get("state", ck)


def main():
    t = load_tensors(sys.argv[1])
    ranks, dens = [4, 16, 64], [0.0, 0.02, 0.10]
    print("cells = storage_ratio/relative_error for (rank k, sparse density d):")
    print(f"{'tensor':28s} {'shape':>12s}  " + " ".join(f"k{k}/d{d:.2f}".rjust(10) for k in ranks for d in dens))
    for name, W in t.items():
        if W.ndim != 2 or min(W.shape) < 32 or "tok" in name or "pos" in name or "head" in name:
            continue
        cells = []
        for k in ranks:
            for d in dens:
                r, _, rel = decompose(W, k, d)
                cells.append(f"{r:.2f}/{rel:.2f}")
        print(f"{name:28s} {str(tuple(W.shape)):>12s}  " + " ".join(c.rjust(10) for c in cells))


if __name__ == "__main__":
    main()
