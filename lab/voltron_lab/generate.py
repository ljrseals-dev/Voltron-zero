"""Load a checkpoint and complete a prompt (or run an interactive loop).

  python -m voltron_lab.generate runs/hybrid "def fibonacci(n):"
  python -m voltron_lab.generate runs/hybrid            # interactive
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from .model import GPT, Config


def load(run_dir: str) -> GPT:
    ck = torch.load(Path(run_dir) / "model.pt", map_location="cpu")
    m = GPT(Config(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    return m.eval()


def complete(m: GPT, prompt: str, max_new=300, temperature=0.7, top_k=40) -> str:
    ids = torch.tensor([list(prompt.encode("utf-8"))] or [[10]])
    out = m.generate(ids, max_new, temperature, top_k)[0].tolist()
    return bytes(out).decode("utf-8", errors="replace")


def main():
    m = load(sys.argv[1])
    if len(sys.argv) > 2:
        print(complete(m, " ".join(sys.argv[2:])))
        return
    while True:
        try:
            p = input("\n>>> ")
        except EOFError:
            break
        print(complete(m, p))


if __name__ == "__main__":
    main()
