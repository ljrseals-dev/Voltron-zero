#!/usr/bin/env python3
"""Generate tests/golden/* from the *PyTorch* hybrid model (the lab's own code), so
llm.asm is checked against the original implementation, not a re-implementation.

  PYTHONPATH=/path/to/Voltron-Equation-Lab/src python3 scripts/make_golden.py runs/hybrid_r32/model.pt
"""
import sys
from pathlib import Path

import torch
from voltron_lab.model import GPT, Config

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ["def fibonacci(n):", "import os", "class Foo:"]
ck = torch.load(sys.argv[1], map_location="cpu")
m = GPT(Config(**ck["cfg"])); m.load_state_dict(ck["state"]); m.eval()
out = ROOT / "tests" / "golden"; out.mkdir(parents=True, exist_ok=True)
with torch.no_grad():
    for i, p in enumerate(PROMPTS):
        ids = list(p.encode())
        lg = m(torch.tensor([ids]))[0][0, -1]
        (out / f"logits{i}.txt").write_text("\n".join(f"{v:.6f}" for v in lg.tolist()) + "\n")
        seq = list(ids); gen = []
        for _ in range(60):
            t = int(m(torch.tensor([seq[-m.c.ctx:]]))[0][0, -1].argmax())
            if t == 0 or len(seq) >= m.c.ctx:
                break
            gen.append(t); seq.append(t)
        (out / f"greedy{i}.txt").write_text(bytes(gen).hex() + "\n")
print("golden written for", PROMPTS)
