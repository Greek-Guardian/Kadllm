"""Compile independently checked native byte-alignment plans into compact arrays."""

import argparse
import json
from pathlib import Path
import os
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
import yaml
from transformers import AutoTokenizer
from common_endpoints import Alignment, Plan

ROOT = Path("common-end-runs")
SMOL = "SmolLM3-3B-Base"
LLAMA = "Llama-3.2-3B"


def names(key):
    return yaml.safe_load(
        Path(__file__).with_name("common_endpoints.yaml").read_text()
    )["pairs"][key]["models"]


def init(key):
    global aln
    aln = Alignment(
        *(
            AutoTokenizer.from_pretrained(Path("cross-family-assets") / n)
            for n in names(key)
        )
    )


def compile_chunk(payload):
    key, domain, start, rows = payload
    offsets = [0]
    ids = []
    parents = []
    depths = []
    aligned = []
    shared = []
    indices = []
    rejected = Counter()
    unstable = 0
    for k, row in enumerate(rows):
        row = list(map(int, row))
        if not aln.eligible(row, 16):
            rejected["noncanonical_or_incomplete_window"] += 1
            continue
        p = aln.plan(row)
        unstable += p.unstable
        if len(p.pairs) < 16:
            rejected["insufficient_causal_endpoints"] += 1
            continue
        ends = [b for _, b in p.pairs]
        ids.extend(p.ids)
        parents.extend(p.parents)
        depths.extend(p.depths)
        offsets.append(len(ids))
        aligned.append(p.at_b)
        mask = np.zeros(len(row), dtype=bool)
        mask[ends] = True
        shared.append(mask)
        indices.append(start + k)
    path = ROOT / key / "plans" / f"{domain}_{start:06d}.npz"
    np.savez(
        path,
        ids=np.array(ids, np.int32),
        parents=np.array(parents, np.int32),
        depths=np.array(depths, np.int32),
        offsets=offsets,
        aligned=np.array(aligned, np.int32),
        shared=np.array(shared, bool),
        indices=indices,
    )
    return dict(
        file=path.name,
        valid=len(indices),
        rejected=dict(rejected),
        unstable_endpoints=unstable,
    )


def main(key):
    receiver = names(key)[1]
    root = Path("cross-family-corpus") / (LLAMA if receiver == SMOL else receiver)
    out = ROOT / key / "plans"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with ProcessPoolExecutor(max_workers=16, initializer=init, initargs=(key,)) as pool:
        for entry in json.loads((root / "READY.json").read_text()):
            domain = entry["source"]
            rows = np.load(root / f"{domain}.npy", mmap_mode="r")
            chunks = list(
                pool.map(
                    compile_chunk,
                    (
                        (key, domain, i, rows[i : i + 128])
                        for i in range(0, len(rows), 128)
                    ),
                )
            )
            assert sum(c["valid"] + sum(c["rejected"].values()) for c in chunks) == len(
                rows
            )
            records.append(dict(source=domain, chunks=chunks, original=len(rows)))
            print(domain, len(rows), sum(c["valid"] for c in chunks), flush=True)
    tmp = out / "ready.tmp"
    tmp.write_text(json.dumps(records))
    tmp.replace(out / "READY.json")


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
