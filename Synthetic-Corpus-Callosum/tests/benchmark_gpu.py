"""Compare independent and shared FP32 bridge gradients on the same CUDA batches.

Run with PYTHONPATH=. python tests/benchmark_gpu.py --help.
Timings include synchronized frozen forwards and backward, excluding model loading,
alignment, optimizer steps and autotuning. No parameter update is performed.
"""

import argparse
import json
import statistics
import time
from itertools import islice
from pathlib import Path

import torch

from layer_relay.alignment import load_aligner
from layer_relay.architectures import load_model, text_config
from layer_relay.artifacts import digest
from layer_relay.engine import FrozenPair, enable_strict
from layer_relay.train import batches, initialize, rows


def replay(pair, bridges, samples, chunk, repeats):
    positions, batch = samples[0]
    verdict = pair.autotune(
        *batch, bridges, chunk, positions=positions, cuda_graph=True
    )
    graph = pair._graphs.copy()
    params = [p for bridge in bridges for p in bridge.parameters()]
    arms = ["independent", "shared", "tuned"]
    if graph:
        arms.append("graph")
    durations = {arm: [] for arm in arms}
    peaks = dict.fromkeys(arms, 0)
    references = {}
    for trial in range(repeats + 1):
        for i, (positions, batch) in enumerate(samples):
            offset = trial % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                for p in params:
                    p.grad = None
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                if arm == "independent":
                    loss = [
                        pair.backward(*batch, [m], chunk, positions=positions)[0]
                        for m in bridges
                    ]
                elif arm == "shared":
                    loss = pair._run(
                        *batch, bridges, chunk, 1.0, chunk, positions=positions
                    )
                else:
                    pair._graphs = graph if arm == "graph" else {}
                    loss = pair.backward(*batch, bridges, chunk, positions=positions)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                if trial:
                    durations[arm].append(seconds)
                    peaks[arm] = max(peaks[arm], torch.cuda.max_memory_allocated())
                if arm == "graph" and any(g.failed for g in graph.values()):
                    raise RuntimeError("Graph fell back to eager execution")
                if i not in references:
                    references[i] = (loss, [p.grad.detach().clone() for p in params])
                expected, grads = references[i]
                if loss != expected or not all(
                    torch.isfinite(p.grad).all() and torch.equal(p.grad, g)
                    for p, g in zip(params, grads)
                ):
                    raise RuntimeError(f"Loss or gradient mismatch in {arm}, batch {i}")
    medians = {arm: statistics.median(vals) for arm, vals in durations.items()}
    return dict(
        autotune=verdict,
        seconds=durations,
        median=medians,
        peak_bytes=peaks,
        speedup={arm: medians["independent"] / dt for arm, dt in medians.items()},
        bitwise_equal=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ["donor", "reader"]:
        parser.add_argument("--" + role, required=True)
        parser.add_argument("--" + role + "-cut", required=True, type=int)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--ranks", default="full,64,256")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.batch, args.repeats, args.chunk) < 1:
        parser.error("Supply positive batch, repeat and chunk sizes")
    ranks = [None if r == "full" else int(r) for r in args.ranks.split(",")]
    if len(set(ranks)) != len(ranks) or len(ranks) < 2:
        parser.error("Supply at least two distinct ranks")
    enable_strict()
    torch.manual_seed(1402)
    aligner = load_aligner(args.donor, args.reader)
    records = [sample for sample, _ in islice(rows(args.data, aligner), 2 * args.batch)]
    samples = list(batches(records, args.batch))
    if (
        len(samples) != 2
        or len({(p, a.shape, b.shape) for p, (a, b, _) in samples}) != 1
    ):
        parser.error("The first two batches must have identical shapes and supervision")
    models = [
        load_model(path, dtype=getattr(torch, args.dtype)).cuda()
        for path in (args.donor, args.reader)
    ]
    pair = FrozenPair(*models, args.donor_cut, args.reader_cut)
    widths = [text_config(m).hidden_size for m in models]
    bridges = [m.cuda() for m in initialize(widths, ranks, None)]
    report = replay(pair, bridges, samples, args.chunk, args.repeats)
    print(
        json.dumps(
            dict(
                data_sha256=digest(args.data),
                dtype=args.dtype,
                ranks=ranks,
                cuts=[args.donor_cut, args.reader_cut],
                chunk=args.chunk,
                alignment=aligner.mode,
                shape=list(samples[0][1][1].shape),
                **report,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
