"""Reproduce response-KL math rates from paired correctness flags."""
import csv
from pathlib import Path
import numpy as np


def scores(counts):
    n000, n001, n010, n011, n100, n101, n110, n111 = counts.T
    total = counts.sum(axis=1)
    # A resample can omit an entire conditional stratum.
    with np.errstate(invalid="ignore"):
        return {
            "4B": (n100 + n101 + n110 + n111) / total,
            "27B": (n010 + n011 + n110 + n111) / total,
            "bridge": (n001 + n011 + n101 + n111) / total,
            "rescue": n011 / (n010 + n011),
            "private_gap": n010 / (n010 + n011),
            "loss": n110 / (n110 + n111),
        }


def main():
    with (Path(__file__).resolve().parents[1] / "results/math.csv").open() as f:
        data = list(csv.DictReader(f))
    if len(data) != 2819 or len({(x["task"], x["index"]) for x in data}) != 2819:
        raise ValueError("Incomplete or duplicate items")
    rng = np.random.default_rng(1221)
    print("task,metric,percent,lower95,upper95")
    for task, n in (("gsm8k", 1319), ("math500", 500), ("svamp", 1000)):
        counts = np.zeros((10001, 8), dtype=np.int64)
        for group in ("A", "B"):
            items = [int(r["S"] + r["L"] + r["B"], 2) for r in data
                     if r["task"] == task and r["stratum"] == group]
            observed = np.bincount(items, minlength=8)
            counts[0] += observed
            draws = rng.multinomial(len(items), [1 / len(items)] * len(items), size=10000)
            counts[1:] += draws @ np.eye(8, dtype=np.int64)[items]
        if counts[0].sum() != n:
            raise ValueError(task)
        for name, values in scores(counts).items():
            lo, hi = np.nanpercentile(values[1:] * 100, [2.5, 97.5])
            print(f"{task},{name},{values[0]*100:.2f},{lo:.2f},{hi:.2f}")


if __name__ == "__main__":
    main()
