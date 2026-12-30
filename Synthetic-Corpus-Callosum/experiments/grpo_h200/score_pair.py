"""Pair frozen baseline and GRPO results by key, validating all expected denominators."""

import sys
import json
from pathlib import Path
from collections import defaultdict
import statistics as st
import random


def read(root):
    out = {}
    for f in root.glob("llama-qwen-relay-*.jsonl"):
        for line in f.read_text().splitlines():
            row = json.loads(line)
            if row["task"] in ("squad", "math500", "articles"):
                key = (row["task"], row["index"])
                assert key not in out
                out[key] = row
    return out


def main():
    old, new = (
        read(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("baseline")),
        read(Path(".")),
    )
    assert old.keys() == new.keys()
    values = defaultdict(list)
    for (task, i), base in old.items():
        now = new[(task, i)]
        if task == "articles":
            assert now["prompt"] == base["prompt"]
            for n in (128, 256):

                def rep(row):
                    ids = row["tokens"][:n]
                    assert len(ids) == n
                    return 1 - len(set(zip(ids, ids[1:], ids[2:], ids[3:]))) / (n - 3)

                values[f"rep4_{n}"].append([rep(base), rep(now)])
        else:
            assert base["question"] == now["question"] and base["gold"] == now["gold"]
            for name, fn in (
                ("correct", lambda r: int(r["correct"])),
                ("parsed", lambda r: int(r.get("pred") is not None)),
            ):
                values[f"{task}_{name}"].append([fn(base), fn(now)])
    for key, pairs in values.items():
        n = len(pairs)
        expected = (
            120 if key.startswith("rep") else 512 if key.startswith("squad") else 500
        )
        assert n == expected
        oldv, newv = zip(*pairs)
        delta = [b - a for a, b in pairs]
        rng = random.Random(811)
        boot = sorted(st.fmean(rng.choices(delta, k=n)) for _ in range(2000))
        print(
            json.dumps(
                dict(
                    metric=key,
                    n=n,
                    before=st.fmean(oldv),
                    after=st.fmean(newv),
                    paired_delta=st.fmean(delta),
                    ci95=[boot[49], boot[1949]],
                )
            )
        )


if __name__ == "__main__":
    main()
