"""Recompute Table 4 Qwenlet rows from anonymized paired flags."""
import csv
from pathlib import Path
import numpy as np


def main():
    path = Path(__file__).resolve().parents[1] / "results/qwenlet-items.csv"
    with path.open() as stream:
        items = list(csv.reader(stream))
    if len(items) != 512 or len({r[1] for r in items}) != 512:
        raise ValueError("Expected distinct evaluation groups")
    print("task,rank,accuracy,retention,delta_vs_full,lower95,upper95,parsed,limit")
    for task in ("squad", "gsm8k"):
        data = np.array([r[3:] for r in items if r[0] == task], dtype=float).reshape(256,4,4)
        draws = np.random.default_rng(1221).multinomial(256, [1/256]*256, size=10000)
        full = data[:, 0, 1]
        for j, label in enumerate(("full", "16", "32", "64")):
            parsed, correct, limit, _ = data[:, j].T
            delta = correct - full
            ci = np.percentile(draws @ delta / 256, [2.5, 97.5])
            metrics = [correct.mean(), correct.sum()/full.sum(), delta.mean(), *ci, parsed.mean(), limit.mean()]
            print(task, label, *(f"{100*v:.2f}" for v in metrics), sep=",")


if __name__ == "__main__":
    main()
