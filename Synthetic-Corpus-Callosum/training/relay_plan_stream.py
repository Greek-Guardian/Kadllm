"""Produce exact donor plans ahead of training, keyed to published receiver windows."""

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from common_endpoints import Alignment, Plan


def identity(stream, models):
    h = hashlib.sha256()
    for path in [
        stream / "READY.json",
        Path(sys.modules[Alignment.__module__].__file__),
    ]:
        h.update(path.read_bytes())
    for model in models:
        for file in [
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ]:
            path = Path("cross-family-assets") / model / file
            h.update(path.read_bytes() if path.exists() else b"")
    return dict(version=1, models=list(models), digest=h.hexdigest())


def pack(indices, rows, plans):
    meta = np.array(
        [[len(p.ids), len(p.at_b), len(p.pairs), p.unstable] for p in plans],
        dtype="<i4",
    )
    vectors = [
        np.asarray(v, dtype="<i4").ravel()
        for p in plans
        for v in (p.ids, p.parents, p.depths, p.at_b, p.pairs)
    ]
    # Bind payload to the actual sample IDs and token bytes.
    digest = hashlib.sha256(json.dumps(indices).encode() + rows.tobytes()).digest()
    return digest + meta.tobytes() + np.concatenate(vectors).tobytes()


def unpack(blob, indices, rows):
    digest = hashlib.sha256(json.dumps(indices).encode() + rows.tobytes()).digest()
    if blob[:32] != digest:
        raise ValueError("Alignment plan and receiver windows differ")
    data = np.frombuffer(blob, dtype="<i4", offset=32)
    meta = data[: len(rows) * 4].reshape(-1, 4)
    pos = meta.size
    result = []
    for n, b, k, unstable in meta:
        end = pos + 3 * n + b + 2 * k
        a, parents, depths, at, pairs = np.split(
            data[pos:end], [n, 2 * n, 3 * n, 3 * n + b]
        )
        result.append(Plan(a, parents, depths, at, pairs.reshape(-1, 2), unstable))
        pos = end
    if pos != data.size:
        raise ValueError("Invalid alignment payload length")
    return result


def produce_batch(indices):
    rows = np.stack([_data[s][i] for s, i in indices])
    return pack(indices, rows, [_alignment.plan(row.tolist()) for row in rows])


def write_stream(
    stream, models, output, start, steps, workers, batch, cycle, lookahead
):
    global _data, _alignment
    from transformers import AutoTokenizer

    if steps < 0 or start < 0 or lookahead < 1:
        raise ValueError("Invalid step range or lookahead")
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(identity(stream, models), batch=batch, cycle=list(cycle))
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Output belongs to a different run")
    tmp = output / "manifest.tmp"
    tmp.write_text(json.dumps(manifest))
    tmp.replace(manifest_path)
    _alignment = Alignment(
        *(
            AutoTokenizer.from_pretrained(Path("cross-family-assets") / m)
            for m in models
        )
    )
    _data = {
        s: np.memmap(stream / (s + ".bin"), dtype="<i4", mode="r").reshape(-1, 512)
        for s in set(cycle)
    }
    order = list(cycle) * (batch // len(cycle))
    quota = Counter(order)
    offsets = Counter()
    pattern = []
    for s in order:
        pattern.append((s, offsets[s]))
        offsets[s] += 1
    if len(order) != batch or batch % 8:
        raise ValueError("Expected full training batches of eight-window chunks")
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:

        def submit(step, wait):
            while True:
                counts = json.loads((stream / "counts.json").read_text())
                if all(counts[s][1] >= (step + 1) * n for s, n in quota.items()):
                    break
                if (stream / "FAILED").exists():
                    raise RuntimeError("Input stream failed")
                if not wait:
                    return None
                time.sleep(0.1)
            indices = [(s, step * quota[s] + i) for s, i in pattern]
            return [
                pool.submit(produce_batch, indices[k : k + 8])
                for k in range(0, batch, 8)
            ]

        pending = {}
        for step in range(start, start + steps):
            # A slower raw-data source must not delay publication of a ready step.
            for n in range(step, min(step + lookahead, start + steps)):
                if n not in pending and not (output / f"{n}.zip").exists():
                    tasks = submit(n, n == step)
                    if tasks is not None:
                        pending[n] = tasks
            if step not in pending:
                continue
            tmp = output / f"{step}.tmp"
            with zipfile.ZipFile(tmp, "w") as z:
                for i, future in enumerate(pending.pop(step)):
                    z.writestr(str(i), future.result())
            tmp.replace(output / f"{step}.zip")
            print(
                json.dumps(
                    dict(
                        step=step,
                        time=time.time(),
                        bytes=tmp.with_suffix(".zip").stat().st_size,
                    )
                ),
                flush=True,
            )


def main():
    import fcntl

    import yaml
    from heavy_relay_train import CYCLE

    p = argparse.ArgumentParser()
    p.add_argument("pair")
    p.add_argument("output", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--steps", type=int)
    p.add_argument("--workers", type=int)
    p.add_argument("--lookahead", type=int)
    args = p.parse_args()
    cfg = yaml.safe_load(Path("cross_family_relay.yaml").read_text())["train"]
    recipe = yaml.safe_load(Path("common_endpoints.yaml").read_text())["pairs"][
        args.pair
    ]
    models = recipe["models"]
    receiver = "Llama-3.2-3B" if models[1].startswith("SmolLM") else models[1]
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "producer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failed = args.output / "FAILED"
        failed.unlink(missing_ok=True)
        try:
            write_stream(
                Path("single-pass-v1") / receiver / "stream",
                models,
                args.output,
                args.start,
                args.steps if args.steps is not None else cfg["steps"] - args.start,
                args.workers if args.workers is not None else recipe["plan_workers"],
                cfg["global_batch"],
                CYCLE,
                args.lookahead
                if args.lookahead is not None
                else recipe["plan_lookahead_steps"],
            )
        except BaseException as exc:
            failed.write_text(str(exc))
            raise


class PlanReader:
    def __init__(self, directory, stream, models):
        self.directory = Path(directory)
        self.expected = identity(stream, models)
        self.manifest = None
        self.archive = None
        self.slots = {}

    def select(self, step, indices, rank, batch, world, cycle):
        target = self.directory / f"{step}.zip"
        while not target.exists():
            failed = self.directory / "FAILED"
            if failed.exists():
                raise RuntimeError(failed.read_text())
            time.sleep(0.02)
        if self.manifest is None:
            self.manifest = json.loads((self.directory / "manifest.json").read_text())
            if self.manifest != dict(self.expected, batch=batch, cycle=list(cycle)):
                raise ValueError("Training configuration differs from plan producer")
        if self.archive is not None:
            self.archive.close()
        self.archive = zipfile.ZipFile(target)
        self.partial = {}
        self.slots = {
            tuple(indices[i : i + 8]): str((rank * (batch // world) + i) // 8)
            for i in range(0, len(indices), 8)
        }

    def read(self, indices, rows):
        return unpack(self.archive.read(self.slots.pop(tuple(indices))), indices, rows)

    def plans(self, indices, data):
        if self.archive is None:
            raise RuntimeError("Call select() before reading a training plan")
        def read_group(group):
            rows = np.stack([data[source][i] for source, i in group])
            return self.read(group, rows)

        group = tuple(indices)
        if group in self.slots:
            return read_group(group)
        # A different training microbatch can split or combine stored groups.
        plans = []
        for index in indices:
            if index not in self.partial:
                stored = next(chunk for chunk in self.slots if index in chunk)
                self.partial.update(zip(stored, read_group(stored), strict=True))
            plans.append(self.partial.pop(index))
        return plans


if __name__ == "__main__":
    main()
