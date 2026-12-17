"""Byte-level corpus. Default: Python standard-library source (offline, code-oriented,
matches the repo's `code_generation_accuracy` objective). Any text/dir can be used."""

from __future__ import annotations

import sysconfig
from pathlib import Path

import numpy as np
import torch


def build_corpus(root: str | None = None, max_bytes: int = 12_000_000, pattern: str = "*.py") -> bytes:
    root_p = Path(root or sysconfig.get_paths()["stdlib"])
    files = sorted(root_p.rglob(pattern)) if root_p.is_dir() else [root_p]
    chunks, n = [], 0
    for f in files:
        if "site-packages" in f.parts or "test" in f.parts or "tests" in f.parts:
            continue
        try:
            b = f.read_bytes()
        except OSError:
            continue
        if len(b) < 200 or len(b) > 200_000:
            continue
        chunks.append(b + b"\n\x00\n")  # \x00 = document separator
        n += len(b)
        if n >= max_bytes:
            break
    return b"".join(chunks)


class Batcher:
    def __init__(self, data: bytes, ctx: int, val_frac: float = 0.05, seed: int = 0):
        arr = torch.from_numpy(np.frombuffer(data, dtype=np.uint8).astype(np.int64))
        cut = int(len(arr) * (1 - val_frac))
        self.train, self.val, self.ctx = arr[:cut], arr[cut:], ctx
        self.g = torch.Generator().manual_seed(seed)

    def get(self, split: str, bs: int):
        d = self.train if split == "train" else self.val
        ix = torch.randint(0, len(d) - self.ctx - 1, (bs,), generator=self.g)
        x = torch.stack([d[i:i + self.ctx] for i in ix])
        y = torch.stack([d[i + 1:i + 1 + self.ctx] for i in ix])
        return x, y
