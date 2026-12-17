"""Train a byte-level GPT with dense or hybrid (B + UV^T + S) linear layers.

  python -m voltron_lab.train --linear hybrid --minutes 10 --out runs/hybrid
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from .data import Batcher, build_corpus
from .model import GPT, Config


@torch.no_grad()
def evaluate(model, batcher, iters=20, bs=16):
    model.eval()
    ls = [model(*batcher.get("val", bs))[1].item() for _ in range(iters)]
    model.train()
    return sum(ls) / len(ls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--linear", choices=["dense", "hybrid"], default="dense")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--density", type=float, default=0.02)
    ap.add_argument("--n_terms", type=int, default=4)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--d_model", type=int, default=192)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    cfg = Config(a.n_layer, a.n_head, a.d_model, a.ctx, a.linear, a.rank, a.density, a.n_terms)
    model = GPT(cfg)
    rep = model.storage_report()
    print(json.dumps({k: v for k, v in rep.items() if k != "config"}))
    data = Batcher(build_corpus(a.data), a.ctx, seed=a.seed)
    print(f"corpus: {len(data.train)+len(data.val):,} bytes")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    budget = a.minutes * 60
    t0, step, tokens, log = time.time(), 0, 0, []
    while True:
        el = time.time() - t0
        if el > budget:
            break
        frac = el / budget  # time-based cosine schedule (fair across variants)
        lr = a.lr * min(1.0, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = data.get("train", a.bs)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1; tokens += x.numel()
        if step % 100 == 0:
            vl = evaluate(model, data)
            log.append({"step": step, "tokens": tokens, "sec": round(el), "train": loss.item(), "val": vl})
            print(f"step {step:5d} | {el:5.0f}s | train {loss.item():.3f} | val {vl:.3f} | bpb {vl/math.log(2):.3f}", flush=True)

    final = evaluate(model, data, iters=50)
    res = {"final_val_loss": final, "val_bits_per_byte": final / math.log(2), "steps": step,
           "tokens_seen": tokens, "storage": rep, "log": log}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    torch.save({"cfg": rep["config"], "state": model.state_dict()}, out / "model.pt")
    print(f"DONE val_loss={final:.4f} bpb={final/math.log(2):.4f} steps={step}")


if __name__ == "__main__":
    main()
