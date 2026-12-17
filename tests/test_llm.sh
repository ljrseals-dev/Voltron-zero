#!/usr/bin/env bash
# Checks src/llm.asm (the exact file linked into the kernel) against golden output produced by the
# PyTorch hybrid model in Voltron-Equation-Lab (scripts/make_golden.py).
set -e
cd "$(dirname "$0")/.."
H=build/llm_harness; fail=0; i=0
for P in "def fibonacci(n):" "import os" "class Foo:"; do
  $H logits "$P" > build/_a.txt
  python3 - "$P" tests/golden/logits$i.txt <<'PY' || fail=1
import sys, numpy as np
a, r = np.loadtxt('build/_a.txt'), np.loadtxt(sys.argv[2])
d = np.abs(a - r).max(); ok = d < 1e-3 and a.argmax() == r.argmax()
print(("PASS" if ok else "FAIL"), "logits vs torch", repr(sys.argv[1]), "max|diff|=%.2e" % d); sys.exit(0 if ok else 1)
PY
  [ "$($H greedy "$P" 60)" = "$(cat tests/golden/greedy$i.txt)" ] && echo "PASS greedy 60 bytes vs torch: $P" || { echo "FAIL greedy: $P"; fail=1; }
  i=$((i+1))
done
exit $fail
