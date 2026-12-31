"""Compare a complete set of fresh predictions with the published item flags."""

import argparse
import csv
import json
from pathlib import Path


def compare(files):
    reference = Path(__file__).resolve().parents[1] / "results/qwenlet-items.csv"
    with reference.open() as f:
        expected = {
            int(r[2]): tuple(map(int, r[-4:])) for r in csv.reader(f) if r[0] == "gsm8k"
        }
    actual = {}
    for path in files:
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                index = row["index"]
                if index in actual:
                    raise ValueError(f"Duplicate question {index}")
                actual[index] = (
                    row["pred"] is not None,
                    row["correct"],
                    row["stop"] == "length",
                    len(row["tokens"]),
                )
    if len(expected) != 256 or actual.keys() != expected.keys():
        raise ValueError("Expected exactly the Table 4 GSM8K questions")
    report = {}
    for j, name in enumerate(("parsed", "correct", "limit", "tokens")):
        changed = sorted(i for i in expected if actual[i][j] != expected[i][j])
        report[name] = dict(
            observed=sum(v[j] for v in actual.values()),
            paper=sum(v[j] for v in expected.values()),
            changed=changed,
        )
    report["accuracy_percent"] = 100 * report["correct"]["observed"] / len(actual)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path, nargs="+")
    print(json.dumps(compare(p.parse_args().predictions), indent=2))
