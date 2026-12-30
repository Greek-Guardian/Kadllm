"""One use of every selected window, computing the frozen features on demand."""

import time
import yaml
from relay_plan_stream import PlanReader
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from relay_plan_prefetch import initialize_worker, plan_batch
import json
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist

from base_kl import kl
from common_endpoint_train import gather
from common_endpoints import Plan
from heavy_relay_train import CYCLE, Corpus


class SinglePassCorpus(Corpus):
    def __init__(self, pair):
        self.pair = pair
        _, receiver = pair.names
        pool = "Llama-3.2-3B" if receiver.startswith("SmolLM") else receiver
        self.root = Path("single-pass-v1") / pool / "stream"
        self.data = {}
        for source in set(CYCLE):
            size = CYCLE.count(source) * 160000
            self.data[source] = np.memmap(
                self.root / (source + ".bin"), mode="r", dtype="<i4", shape=(size, 512)
            )
        self.wait_for(0)
        if pair.aln.identical:
            assert pair.aln.a.eos_token_id == pair.aln.b.eos_token_id
        self.state = {}
        self.pending = {}
        self.workers = None
        self.pipeline = yaml.safe_load(
            Path(__file__).with_name("common_endpoints.yaml").read_text()
        )["pairs"][pair.key]
        self.plan_reader = None
        if self.pipeline.get("precompute_alignment", False):
            directory = self.root.parent / "alignment-plans" / pair.key
            self.plan_reader = PlanReader(directory, self.root, pair.names)

    def schedule(self, step, rank, global_batch):
        if step >= 10000:
            return
        indices = self.step_indices(step, rank, global_batch)
        for start in range(0, len(indices), 8):
            batch = tuple(indices[start : start + 8])
            if batch not in self.pending:
                rows = np.stack([self.data[s][i] for s, i in batch])
                self.pending[batch] = self.workers.submit(plan_batch, rows)

    def positions(self, source, start, count):
        return range(start, start + count)

    def wait_for(self, step):
        while True:
            state = json.loads((self.root / "counts.json").read_text())
            if all(
                state[s][1] >= max(256, (step + 1) * 16 * CYCLE.count(s))
                for s in set(CYCLE)
            ):
                return
            if (self.root / "FAILED").exists():
                raise RuntimeError("Stream publisher failed")
            time.sleep(2)

    def indices(self, step, rank, global_batch):
        self.wait_for(step)
        if self.plan_reader is not None:
            indices = self.step_indices(step, rank, global_batch)
            self.plan_reader.select(
                step, indices, rank, global_batch, dist.get_world_size(), CYCLE
            )
            return indices
        if not self.pair.aln.identical:
            if self.workers is None:
                # Forkserver children start without the training process CUDA state.
                models = [str(Path("cross-family-assets") / n) for n in self.pair.names]
                self.workers = ProcessPoolExecutor(
                    4,
                    mp_context=mp.get_context("forkserver"),
                    initializer=initialize_worker,
                    initargs=tuple(models),
                )
            self.schedule(step, rank, global_batch)
            if step + 1 < 10000:
                state = json.loads((self.root / "counts.json").read_text())
                if all(
                    state[s][1] >= (step + 2) * 16 * CYCLE.count(s) for s in set(CYCLE)
                ):
                    self.schedule(step + 1, rank, global_batch)
        return self.step_indices(step, rank, global_batch)

    def step_indices(self, step, rank, global_batch):
        virtual = 8 // dist.get_world_size()
        result = []
        for r in range(rank * virtual, (rank + 1) * virtual):
            result.extend(super().indices(step, r, global_batch))
        return result

    def plans(self, indices):
        if self.plan_reader is not None:
            return self.plan_reader.plans(indices, self.data)
        future = self.pending.pop(tuple(indices), None)
        if future is not None:
            return future.result()
        return self.calibration_plans(indices)

    def calibration_plans(self, indices):
        """Align directly, even when training batches use precomputed plans."""
        plans = []
        for source, i in indices:
            ids = self.data[source][i].tolist()
            if self.pair.aln.identical:
                ordinary = [
                    (j, j) for j, x in enumerate(ids) if x != self.pair.bt.eos_token_id
                ]
                plans.append(
                    Plan(
                        ids,
                        range(-1, len(ids) - 1),
                        range(len(ids)),
                        range(len(ids)),
                        ordinary,
                    )
                )
            else:
                plans.append(self.pair.aln.plan(ids))
            assert len(plans[-1].pairs) >= 16
        return plans


def online_loss(pair, bridge, corpus, indices):
    with torch.no_grad():
        ids = corpus.batch(indices, "cuda")
        plans = corpus.plans(indices)
        pos = pair.positions(plans)
        x = pair.aligned_plans(plans)
        y = gather(pair.b(ids, use_cache=False).last_hidden_state, pos)
        teacher = pair.head(y).float()
    return kl(pair.head(gather(pair.hidden(bridge(x)), pos)).float(), teacher)


if __name__ == "__main__":
    import sys
    from cross_family_train import main

    main(False, common_key=sys.argv[1], single_pass=True)
