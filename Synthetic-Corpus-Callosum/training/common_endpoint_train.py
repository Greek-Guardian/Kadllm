"""Common-endpoint relay training. Optimizer and schedule shared with the previous run."""

import json
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import yaml
from transformers import AutoTokenizer
from common_endpoint_data import names, ROOT, SMOL, LLAMA
from common_endpoints import Alignment, Plan
from cross_family_grid import load, layers
from cross_family_train import Pair, TRAIN, TAIL
from base_kl import Bridge, kl
from heavy_relay_train import Corpus, SOURCES
from long_relay import raw


class Plans(Corpus):
    def __init__(self, key):
        self.root = ROOT / key / "plans"
        receiver = names(key)[1]
        source = Path("cross-family-corpus") / (LLAMA if receiver == SMOL else receiver)
        self.state = {}
        self.data = {}
        self.chunks = {}
        for entry in json.loads((self.root / "READY.json").read_text()):
            name = entry["source"]
            chunks = []
            for c in entry["chunks"]:
                with np.load(self.root / c["file"]) as d:
                    chunks.append({k: d[k] for k in d.files})
            idx = np.concatenate([c["indices"].astype(int) for c in chunks])
            self.data[name] = np.load(source / f"{name}.npy")[idx]
            self.chunks[name] = (np.cumsum([len(c["indices"]) for c in chunks]), chunks)

    def indices(self, step, rank, global_batch):
        virtual = 8 // dist.get_world_size()
        indices = []
        for r in range(rank * virtual, (rank + 1) * virtual):
            indices.extend(super().indices(step, r, global_batch))
        return indices

    def plans(self, indices):
        result = []
        for name, i in indices:
            ends, chunks = self.chunks[name]
            block = int(np.searchsorted(ends, i, side="right"))
            row = i - (int(ends[block - 1]) if block else 0)
            c = chunks[block]
            lo, hi = c["offsets"][row : row + 2]
            mapped = c["aligned"][row]
            result.append(
                Plan(
                    c["ids"][lo:hi],
                    c["parents"][lo:hi],
                    c["depths"][lo:hi],
                    mapped,
                    [(mapped[b], b) for b in np.flatnonzero(c["shared"][row])],
                )
            )
        return result


def gather(h, indices):
    return h[torch.arange(len(indices), device=h.device)[:, None], indices]


def branch_forward(stack, plans):
    dev = next(stack.parameters()).device
    width = max(len(p.ids) for p in plans)
    ids = np.zeros((len(plans), width), np.int64)
    depths = ids.copy()
    tree = any(
        len(p.parents) > 1
        and np.any(np.asarray(p.parents)[1:] != np.arange(len(p.parents) - 1))
        for p in plans
    )
    mask = np.zeros((len(plans), 1, width, width), bool) if tree else None
    for i, p in enumerate(plans):
        n = len(p.ids)
        ids[i, :n] = p.ids
        depths[i, :n] = p.depths
        if tree:
            mask[i, 0, :n, :n] = p.mask()
            if n < width:
                mask[i, 0, n:, 0] = True
    kwargs = {}
    if tree:
        # Transformers treats a supplied 4D mask as final. Explicit 0/-inf
        # makes both attention and position clocks independent of node layout.
        mask = torch.from_numpy(mask).to(dev)
        kwargs["attention_mask"] = torch.zeros(
            mask.shape, dtype=next(stack.parameters()).dtype, device=dev
        ).masked_fill_(~mask, float("-inf"))
    return stack(
        torch.from_numpy(ids).to(dev),
        position_ids=torch.from_numpy(depths).to(dev),
        use_cache=False,
        **kwargs,
    ).last_hidden_state


class CommonPair(Pair):
    def __init__(self, key):
        self.key = key
        self.names = names(key)
        self.a, _, at = load(self.names[0])
        self.b, self.head, self.bt = load(self.names[1])
        recipe = yaml.safe_load(
            Path(__file__).with_name("common_endpoints.yaml").read_text()
        )["pairs"][key]
        self.i, self.j = (
            recipe["cuts"] or json.loads((ROOT / key / "grid.json").read_text())["cuts"]
        )
        self.a.layers = self.a.layers[: self.i + 1]
        self.a.norm = torch.nn.Identity()
        self.aln = Alignment(at, self.bt)
        self.m = Bridge(self.a.config.hidden_size, self.b.config.hidden_size).cuda()
        self.old = AutoTokenizer.from_pretrained("Qwen3-4B-Base")
        self.validation_plans = {}

    def aligned_plans(self, plans):
        h = branch_forward(self.a, plans)
        return gather(
            h,
            torch.as_tensor(
                np.array([p.at_b for p in plans]), device=h.device, dtype=torch.long
            ),
        )

    def positions(self, plans):
        return torch.tensor(
            [[b for _, b in p.pairs[-TAIL:]] for p in plans],
            device="cuda",
            dtype=torch.long,
        )

    def objective(self, ids, bridge):
        key = tuple(ids[0].tolist())
        if key not in self.validation_plans:
            self.validation_plans[key] = self.aln.plan(key)
        p = self.validation_plans[key]
        pos = self.positions([p])
        with torch.no_grad():
            x = self.aligned_plans([p])
            teacher = self.head(
                gather(self.b(ids, use_cache=False).last_hidden_state, pos)
            ).float()
        return kl(self.head(gather(self.hidden(bridge(x)), pos)).float(), teacher)


@torch.no_grad()
def refit(pair, corpus, rank):
    da, db = pair.a.config.hidden_size, pair.b.config.hidden_size
    cross = torch.zeros(db, da, device="cuda", dtype=torch.float64)
    sx, sy = cross[0].clone(), cross[:, 0].clone()
    energy = cross.new_zeros(3)
    for source in SOURCES:
        for first in range(rank, 256, 4 * dist.get_world_size()):
            indices = [
                (source, k)
                for k in range(
                    first,
                    min(first + 4 * dist.get_world_size(), 256),
                    dist.get_world_size(),
                )
            ]
            ids = corpus.batch(indices, "cuda")
            # Calibration rows are independent of the step-specific plan archive.
            plans = getattr(corpus, "calibration_plans", corpus.plans)(indices)
            x = pair.aligned_plans(plans)
            with layers(pair.b, 0, pair.j + 1, False):
                y = pair.b(ids, use_cache=False).last_hidden_state
            idx = [(r, b) for r, p in enumerate(plans) for _, b in p.pairs[::8]]
            r, b = torch.tensor(idx, device="cuda").T
            x, y = x[r, b].double(), y[r, b].double()
            cross.addmm_(y.T, x)
            sx += x.sum(0)
            sy += y.sum(0)
            energy += torch.stack(
                (x.square().sum(), y.square().sum(), x.new_tensor(len(x)))
            )
    for stat in (cross, sx, sy, energy):
        dist.reduce(stat, 0)
    if rank == 0:
        n = energy[-1]
        u, _, v = torch.linalg.svd(
            (cross - sy[:, None] * sx / n).float(), full_matrices=False, driver="gesvd"
        )
        w = (u @ v) * (
            (energy[1] - sy.dot(sy) / n) / (energy[0] - sx.dot(sx) / n)
        ).sqrt().float()
        pair.m.linear.weight.copy_(w)
        pair.m.linear.bias.copy_((sy / n).float() - w @ (sx / n).float())


@torch.no_grad()
def cache_features(pair, corpus, root, rank):
    root.mkdir(exist_ok=True, parents=True)
    stores = {}
    for domain, rows in corpus.data.items():
        specs = [
            ("donor", np.uint16, (512, pair.a.config.hidden_size)),
            ("teacher", np.uint16, (TAIL, pair.b.config.hidden_size)),
            ("positions", np.int32, (TAIL,)),
        ]
        paths = [root / f"{domain}-{tag}.npy" for tag, _, _ in specs]
        ready = torch.tensor(
            rank == 0 and (root / f"{domain}.ready").exists(), device="cuda"
        )
        dist.broadcast(ready, 0)
        if not ready.item():
            if rank == 0:
                for path, (_, dtype, shape) in zip(paths, specs):
                    arr = np.lib.format.open_memmap(
                        path, mode="w+", dtype=dtype, shape=(len(rows), *shape)
                    )
                    del arr
            dist.barrier()
            arr = [np.load(p, mmap_mode="r+") for p in paths]
            end = len(rows) * (rank + 1) // dist.get_world_size()
            for i in range(len(rows) * rank // dist.get_world_size(), end, 4):
                j = min(i + 4, end)
                idx = [(domain, k) for k in range(i, j)]
                ids = corpus.batch(idx, "cuda")
                plans = corpus.plans(idx)
                pos = pair.positions(plans)
                x = pair.aligned_plans(plans)
                y = gather(pair.b(ids, use_cache=False).last_hidden_state, pos)
                for store, value in zip(arr[:2], (x, y)):
                    store[i:j] = value.contiguous().view(torch.uint16).cpu().numpy()
                arr[2][i:j] = pos.cpu().numpy()
            for store in arr:
                store.flush()
            dist.barrier()
            if rank == 0:
                (root / f"{domain}.ready").touch()
                print("cached", domain, len(rows), flush=True)
        dist.barrier()
        stores[domain] = [np.load(p, mmap_mode="r") for p in paths]
    return stores


def cached_loss(pair, bridge, stores, indices):
    x, y, pos = [
        torch.from_numpy(np.stack([stores[d][i][r] for d, r in indices])).cuda()
        for i in range(3)
    ]
    projected = pair.hidden(bridge(x.view(torch.bfloat16)))
    return kl(
        pair.head(gather(projected, pos.long())).float(),
        pair.head(y.view(torch.bfloat16)).float(),
    )


if __name__ == "__main__":
    import sys
    from cross_family_train import main

    main(False, common_key=sys.argv[1])
