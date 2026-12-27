"""Six tokens, traced step by step. Run it with: python examples/by_hand.py

The story: we write A=3, B=5 and C=2, ask for A, then write A=7 and ask for A again.
Softmax attention keeps every write in a cache. Linear attention adds every write into
one fixed matrix. The delta rule first removes what the key already reads, then writes.
"""

import numpy as np

from poc.experiments.by_hand import KEYS, TOKENS, trace

np.set_printoptions(precision=2, suppress=True, sign=" ")

result = trace()
print("Keys (2-D unit vectors):", {k: np.array(v) for k, v in KEYS.items()})
print("\nstep token  cache  what happened")
for tok, row in zip(TOKENS, result["tokens"], strict=True):
    if tok["op"] == "write":
        print(
            f"{row['step']:4d} {row['token']:5s}  {row['cache_entries']:5d}"
            f"  delta rule reads {np.array(row['delta_read_before'])} before writing,"
            f" so it writes the error {np.array(row['delta_error'])}"
        )
    else:
        w = " ".join(f"{x:.3f}" for x in row["softmax_weights"])
        print(f"{row['step']:4d} {row['token']:5s}  {row['cache_entries']:5d}  softmax weights {w}")
        print(f"                 softmax reads {np.array(row['softmax_read'])}")
        print(f"                 linear reads  {np.array(row['linear_read'])}")
        print(f"                 delta reads   {np.array(row['delta_read'])}")

print("\nAfter all six tokens, read every key and compare with its latest value:")
print("key  latest   softmax          linear           delta")
for name, r in result["final_reads"].items():
    cells = [np.array(r[k]) for k in ("latest_value", "softmax_read", "linear_read", "delta_read")]
    print(f"{name:3s}  " + "  ".join(str(c) for c in cells))
