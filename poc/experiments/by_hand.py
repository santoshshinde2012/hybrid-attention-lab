"""Six tokens, traced step by step: a growing KV cache against a fixed-size state."""

from typing import Any

import numpy as np

from .base import Experiment

# Six tokens. Each writes a key-value pair, except the two queries, which read.
# Keys are 2-D unit vectors; values are 2-D.
TOKENS: list[dict[str, Any]] = [
    {"token": "A=3", "op": "write", "key": "A", "value": [3.0, 0.0]},
    {"token": "B=5", "op": "write", "key": "B", "value": [0.0, 5.0]},
    {"token": "C=2", "op": "write", "key": "C", "value": [2.0, 2.0]},
    {"token": "?A", "op": "read", "key": "A", "value": None},
    {"token": "A=7", "op": "write", "key": "A", "value": [0.0, 7.0]},
    {"token": "?A", "op": "read", "key": "A", "value": None},
]
KEYS = {"A": [1.0, 0.0], "B": [0.0, 1.0], "C": [0.6, 0.8]}
LATEST = {"A": [0.0, 7.0], "B": [0.0, 5.0], "C": [2.0, 2.0]}


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def trace() -> dict[str, Any]:
    keys: list[np.ndarray] = []
    values: list[np.ndarray] = []
    linear = np.zeros((2, 2))  # S (d_k, d_v)
    delta = np.zeros((2, 2))
    rows = []
    for i, tok in enumerate(TOKENS, start=1):
        k = np.array(KEYS[tok["key"]])
        row: dict[str, Any] = {"step": i, "token": tok["token"], "op": tok["op"], "key": tok["key"]}
        if tok["op"] == "write":
            v = np.array(tok["value"])
            keys.append(k)
            values.append(v)
            linear_old = linear.T @ k
            linear = linear + np.outer(k, v)
            delta_old = delta.T @ k
            delta = delta + np.outer(k, v - delta_old)
            row.update(
                {
                    "value": v.tolist(),
                    "linear_read_before": linear_old.tolist(),
                    "delta_read_before": delta_old.tolist(),
                    "delta_error": (v - delta_old).tolist(),
                }
            )
        else:
            K = np.array(keys)
            V = np.array(values)
            scores = K @ k * 4.0  # a sharp softmax, as a trained model learns to do
            w = softmax(scores)
            row.update(
                {
                    "softmax_weights": w.tolist(),
                    "softmax_read": (w @ V).tolist(),
                    "linear_read": (linear.T @ k).tolist(),
                    "delta_read": (delta.T @ k).tolist(),
                }
            )
        row["cache_entries"] = len(keys)
        row["linear_state"] = linear.tolist()
        row["delta_state"] = delta.tolist()
        rows.append(row)

    # Final check: read every key after all six tokens, and compare with its latest value.
    final = {}
    K = np.array(keys)
    V = np.array(values)
    for name, vec in KEYS.items():
        k = np.array(vec)
        w = softmax(K @ k * 4.0)
        final[name] = {
            "latest_value": LATEST[name],
            "softmax_read": (w @ V).tolist(),
            "linear_read": (linear.T @ k).tolist(),
            "delta_read": (delta.T @ k).tolist(),
        }
    return {"tokens": rows, "final_reads": final, "keys": KEYS}


class ByHand(Experiment):
    name = "01_by_hand"

    def run(self) -> dict[str, Any]:
        return trace()
