"""Run the original 10k-step linear recipe with two token timelines."""

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import hashlib

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from base_kl import Bridge, kl
from cross_family_grid import CFG, LLAMA, QWEN, load, layers
from cross_family_tokens import TokenRelay
from heavy_relay_train import Corpus, SOURCES, atomic_save
from long_relay import raw
from transformers import AutoTokenizer


TRAIN = CFG["train"]
TAIL = TRAIN["supervised_positions"]


class Pair:
    def __init__(self, reverse, initialize=True):
        self.names = (LLAMA, QWEN) if reverse else (QWEN, LLAMA)
        donor, _, at = load(self.names[0])
        self.b, self.head, self.bt = load(self.names[1])
        grid = Path("cross-family-grid") / self.names[1]
        self.i, self.j = json.loads((grid / "grid.json").read_text())["cuts"]
        donor.layers = donor.layers[: self.i + 1]
        donor.norm = torch.nn.Identity()
        self.a = donor
        self.tokens = TokenRelay(at, self.bt)
        self.m = Bridge(donor.config.hidden_size, self.b.config.hidden_size).cuda()
        if initialize:
            self.m.load_state_dict(
                torch.load(grid / "init.pt", map_location="cpu", weights_only=True)
            )
        self.old = AutoTokenizer.from_pretrained("Qwen3-4B-Base")

    @torch.no_grad()
    def aligned(self, ids):
        rows = [self.tokens.sequence(row) for row in ids.tolist()]
        width = max(len(xs) for xs, _ in rows)
        # Right padding lies after every selected state, including for Gated DeltaNet.
        xs = torch.tensor(
            [v + [0] * (width - len(v)) for v, _ in rows], device=ids.device
        )
        ends = torch.tensor([e for _, e in rows], device=ids.device)
        h = self.a(xs, use_cache=False).last_hidden_state
        return h[torch.arange(len(rows), device=ids.device)[:, None], ends]

    def hidden(self, mapped):
        with layers(self.b, self.j + 1, None):
            return self.b(inputs_embeds=mapped, use_cache=False).last_hidden_state

    def objective(self, ids, bridge):
        with torch.no_grad():
            x = self.aligned(ids)
            y = self.head(
                self.b(ids, use_cache=False).last_hidden_state[:, -TAIL:]
            ).float()
        out = self.hidden(bridge(x))
        return kl(self.head(out[:, -TAIL:]).float(), y)

    def article(self, row):
        text = self.old.decode(row["ids"], clean_up_tokenization_spaces=False)
        return torch.tensor(
            [self.bt.encode(text, add_special_tokens=False)], device="cuda"
        )


@torch.no_grad()
def refit(pair, corpus, rank):
    da, db = pair.a.config.hidden_size, pair.b.config.hidden_size
    cross = torch.zeros(db, da, dtype=torch.float64, device="cuda")
    sx, sy = cross[0].clone(), cross[:, 0].clone()
    scale = cross.new_zeros(3)
    for source in SOURCES:
        for first in range(rank, 256, 8 * 4):
            ids = corpus.batch(
                [(source, i) for i in range(first, min(first + 32, 256), 8)], "cuda"
            )
            x = pair.aligned(ids)[:, ::8].flatten(0, 1).double()
            with layers(pair.b, 0, pair.j + 1, False):
                y = (
                    pair.b(ids, use_cache=False)
                    .last_hidden_state[:, ::8]
                    .flatten(0, 1)
                    .double()
                )
            cross.addmm_(y.T, x)
            sx += x.sum(0)
            sy += y.sum(0)
            scale += torch.stack(
                (x.square().sum(), y.square().sum(), x.new_tensor(len(x)))
            )
    for stat in (cross, sx, sy, scale):
        dist.reduce(stat, 0)
    if rank == 0:
        n = scale[2]
        u, _, vt = torch.linalg.svd(
            (cross - torch.outer(sy, sx) / n).float(),
            full_matrices=False,
            driver="gesvd",
        )
        w = (u @ vt) * (
            (scale[1] - sy.dot(sy) / n) / (scale[0] - sx.dot(sx) / n)
        ).sqrt().float()
        pair.m.linear.weight.copy_(w)
        pair.m.linear.bias.copy_((sy / n).float() - w @ (sx / n).float())


@torch.no_grad()
def cache_features(pair, corpus, root, rank):
    root.mkdir(parents=True, exist_ok=True)
    dims = (pair.a.config.hidden_size, pair.b.config.hidden_size)
    stores = {}
    for name, rows in corpus.data.items():
        count = len(rows)
        paths = [root / f"{name}-{label}.npy" for label in ("donor", "teacher")]
        marker = root / f"{name}.ready"
        ready = torch.tensor(rank == 0 and marker.exists(), device="cuda")
        dist.broadcast(ready, 0)
        if not ready.item():
            if rank == 0:
                for path, seq, width in zip(paths, (TRAIN["length"], TAIL), dims):
                    store = np.lib.format.open_memmap(
                        path, mode="w+", dtype=np.uint16, shape=(count, seq, width)
                    )
                    del store
            dist.barrier()
            writes = [np.load(path, mmap_mode="r+") for path in paths]
            end = count * (rank + 1) // 8
            for i in range(count * rank // 8, end, 4):
                j = min(i + 4, end)
                ids = corpus.batch([(name, k) for k in range(i, j)], "cuda")
                outputs = (
                    pair.aligned(ids),
                    pair.b(ids, use_cache=False).last_hidden_state[:, -TAIL:],
                )
                for dest, value in zip(writes, outputs):
                    dest[i:j] = value.contiguous().view(torch.uint16).cpu().numpy()
            for dest in writes:
                dest.flush()
            del writes
            dist.barrier()
            if rank == 0:
                marker.touch()
                print("cached", name, count, flush=True)
        dist.barrier()
        stores[name] = [np.load(path, mmap_mode="r") for path in paths]
    return stores


def cached_loss(pair, bridge, stores, indices):
    features = [
        torch.from_numpy(np.stack([stores[name][slot][row] for name, row in indices]))
        .to(device="cuda")
        .view(torch.bfloat16)
        for slot in (0, 1)
    ]
    x, y = features
    student = pair.head(pair.hidden(bridge(x))[:, -TAIL:]).float()
    return kl(student, pair.head(y).float())


def main(reverse, common_key=None, single_pass=False):
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    world = dist.get_world_size()
    assert world in ((4, 8) if common_key else (8,))
    torch.manual_seed(TRAIN["seed"])
    if common_key:
        import common_endpoint_train as protocol

        pair = protocol.CommonPair(common_key)
        if single_pass:
            from relay_single_pass_train import SinglePassCorpus, online_loss

            corpus = SinglePassCorpus(pair)
        else:
            corpus = protocol.Plans(common_key)
        root = corpus.root
        out = protocol.ROOT / common_key / "train"
        initialize, make_cache, loss_fn = (
            protocol.refit,
            protocol.cache_features,
            protocol.cached_loss,
        )
        if single_pass:
            out = Path("single-pass-v1") / "runs" / common_key
            loss_fn = online_loss
    else:
        pair = Pair(reverse)
        root = Path("cross-family-corpus") / pair.names[1]
        corpus = Corpus(root)
        out = Path("cross-family-runs") / pair.names[1]
        initialize, make_cache, loss_fn = refit, cache_features, cached_loss
    out.mkdir(parents=True, exist_ok=True)
    steps = TRAIN["steps"]
    batch_size = TRAIN["global_batch"]
    micro = TRAIN["microbatch"]
    assert batch_size % (world * micro) == 0
    cfg = dict(
        models=pair.names,
        cuts=(pair.i, pair.j),
        training=TRAIN,
        corpus=hashlib.sha256((root / "READY.json").read_bytes()).hexdigest(),
    )
    latest = out / "latest.pt"
    opt = torch.optim.AdamW(
        [
            dict(
                params=[pair.m.linear.weight], weight_decay=TRAIN["matrix_weight_decay"]
            ),
            dict(params=[pair.m.linear.bias], weight_decay=TRAIN["bias_weight_decay"]),
        ],
        lr=TRAIN["peak_lr"],
        fused=True,
    )
    start, best = 0, float("inf")
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        assert state["config"] == cfg
        pair.m.load_state_dict(state["bridge"])
        opt.load_state_dict(state["optim"])
        start, best = state["step"], state["best"]
    else:
        parent = Path("../single-pass-v1/runs/llama-qwen/final-10000.pt")
        frozen = torch.load(parent, map_location="cpu", weights_only=True)
        assert (
            frozen["step"] == 10000
            and tuple(frozen["config"]["models"]) == tuple(pair.names)
            and tuple(frozen["config"]["cuts"]) == (pair.i, pair.j)
        )
        pair.m.load_state_dict(frozen["bridge"], strict=True)
        if rank == 0:
            print(
                "parent step",
                frozen["step"],
                "sha256",
                hashlib.sha256(parent.read_bytes()).hexdigest(),
                flush=True,
            )
    bridge = DistributedDataParallel(pair.m, device_ids=[rank], broadcast_buffers=False)
    if rank == 0:
        print(cfg, [(g["lr"], g["weight_decay"]) for g in opt.param_groups], flush=True)
    val = [
        (SOURCES.index(row["source"]), pair.article(row))
        for row in raw("val")[rank::world]
    ]
    signature = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    stores = (
        corpus
        if single_pass
        else make_cache(pair, corpus, out / ("features-" + signature), rank)
    )
    pipeline = corpus.pipeline if single_pass else {}
    val_interval = pipeline.get("validation_interval", 64)
    ckpt_interval = pipeline.get("checkpoint_interval", 64)
    for step in range(start, steps):
        for group in opt.param_groups:
            warmup = TRAIN["warmup_steps"]
            peak, floor = TRAIN["peak_lr"], TRAIN["final_lr"]
            group["lr"] = (
                peak * (step + 1) / warmup
                if step < warmup
                else floor
                + (peak - floor)
                * (1 + math.cos(math.pi * (step - warmup + 1) / (steps - warmup)))
                / 2
            )
        indices = corpus.indices(step, rank, batch_size)
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device="cuda")
        batches = [indices[i : i + micro] for i in range(0, len(indices), micro)]
        for idx, batch in enumerate(batches):
            with nullcontext() if idx == len(batches) - 1 else bridge.no_sync():
                loss = loss_fn(pair, bridge, stores, batch) / len(batches)
                loss.backward()
                total += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(
            bridge.parameters(), TRAIN["grad_clip"], error_if_nonfinite=True
        )
        opt.step()
        n = step + 1
        if n <= 8 or n % 16 == 0:
            dist.all_reduce(total, op=dist.ReduceOp.AVG)
            if rank == 0:
                print("train", n, total.item(), norm.item(), flush=True)
        legacy_early = "validation_interval" not in pipeline and n in (1, 16, 32)
        validate = legacy_early or n == steps or n % val_interval == 0
        save = legacy_early or n == steps or n % ckpt_interval == 0
        if validate:
            counts = torch.zeros(len(SOURCES), 2, device="cuda", dtype=torch.float64)
            with torch.no_grad():
                for source, article in val:
                    counts[source, 0] += pair.objective(article, pair.m)
                    counts[source, 1] += 1
            dist.all_reduce(counts)
            avg = (counts[:, 0] / counts[:, 1]).mean().item()
            if rank == 0:
                print("val", n, avg, flush=True)
                if avg < best:
                    best = avg
                    atomic_save(
                        dict(bridge=pair.m.state_dict(), step=n, mean=best),
                        out / "best.pt",
                    )
        if save and rank == 0:
            atomic_save(
                dict(
                    bridge=pair.m.state_dict(),
                    optim=opt.state_dict(),
                    step=n,
                    best=best,
                    config=cfg,
                ),
                latest,
            )
        if save or validate:
            dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reverse", action="store_true")
    main(parser.parse_args().reverse)
