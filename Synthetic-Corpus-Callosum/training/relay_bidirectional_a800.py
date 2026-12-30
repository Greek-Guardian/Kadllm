"""Train both directions on the same windows, reusing native teacher intermediates."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from base_kl import kl
from common_endpoint_train import CommonPair, gather
from cross_family_train import TRAIN, TAIL
from heavy_relay_train import SOURCES, atomic_save
from long_relay import raw
from relay_single_pass_train import SinglePassCorpus, online_loss

KEYS = ("smol-llama", "llama-smol")


class Joint:
    def __init__(self):
        self.pairs = [CommonPair(key) for key in KEYS]
        self.corpus = SinglePassCorpus(self.pairs[0])
        self.states = []
        self.opts = []
        for key, p in zip(KEYS, self.pairs):
            assert p.aln.identical and p.aln.a.eos_token_id == p.bt.eos_token_id
            root = Path("single-pass-v1/runs") / key
            state = torch.load(
                root / "latest.pt", map_location="cpu", weights_only=True
            )
            cfg = state["config"]
            assert (
                cfg["training"] == TRAIN
                and list(cfg["models"]) == list(p.names)
                and tuple(cfg["cuts"]) == (p.i, p.j)
            )
            assert (
                cfg["corpus"]
                == hashlib.sha256(
                    (self.corpus.root / "READY.json").read_bytes()
                ).hexdigest()
            )
            p.m.load_state_dict(state["bridge"])
            opt = torch.optim.AdamW(
                [
                    dict(
                        params=[p.m.linear.weight],
                        weight_decay=TRAIN["matrix_weight_decay"],
                    ),
                    dict(params=[p.m.linear.bias], weight_decay=0),
                ],
                lr=TRAIN["peak_lr"],
                fused=True,
            )
            opt.load_state_dict(state["optim"])
            self.opts.append(opt)
            self.states.append((root, state["step"], state["best"], cfg))
        self.capture = [None, None]
        for k, p in enumerate(self.pairs):
            other = self.pairs[1 - k]
            assert p.names[1] == other.names[0]

            def hook(module, args, value, k=k):
                self.capture[k] = value[0] if isinstance(value, tuple) else value

            p.b.layers[other.i].register_forward_hook(hook)

    def micro(self, ids, scale):
        with torch.no_grad():
            # Input admission excludes all special IDs except the common document separator.
            offsets = torch.arange(ids.shape[1], device=ids.device).expand_as(ids)
            pos = (
                offsets.masked_fill(ids == self.pairs[0].bt.eos_token_id, -1)
                .topk(TAIL)
                .values.flip(-1)
            )
            native = []
            donors = []
            for k, p in enumerate(self.pairs):
                h = p.b(ids, use_cache=False).last_hidden_state
                native.append(p.head(gather(h, pos)).float())
                donors.append(self.capture[k])
                self.capture[k] = None
        losses = []
        for k, p in enumerate(self.pairs):
            hidden = p.hidden(p.m(donors[1 - k]))
            loss = kl(p.head(gather(hidden, pos)).float(), native[k]) * scale
            loss.backward()
            losses.append(loss.detach())
            self.capture[k] = None
        return torch.stack(losses)


def params(j):
    return [p.m.linear.weight for p in j.pairs]


def bench():
    j = Joint()
    inds = [("enwiki", 5010 + i) for i in range(8)]
    ids = j.corpus.batch(inds, "cuda")

    def old():
        values = []
        for p in j.pairs:
            c = j.corpus
            c.pair = p
            loss = online_loss(p, p.m, c, inds)
            loss.backward()
            values.append(loss.detach())
        return torch.stack(values)

    def run(fn):
        for opt in j.opts:
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t = time.monotonic()
        v = fn()
        torch.cuda.synchronize()
        return time.monotonic() - t, v, [w.grad.clone() for w in params(j)]

    # Flash backward uses atomic reductions in normal training. Use deterministic
    # kernels here to isolate differences introduced by teacher-state reuse.
    torch.use_deterministic_algorithms(True)
    _, ref, rg = run(old)
    _, candidate, cg = run(lambda: j.micro(ids, 1))
    assert torch.equal(ref, candidate) and all(
        torch.equal(a, b) for a, b in zip(rg, cg)
    )
    print("deterministic loss and weight gradients match", flush=True)
    torch.use_deterministic_algorithms(False)
    sums = [[], []]
    for i in range(5):
        first, a, g = run(old)
        second, b, h = run(lambda: j.micro(ids, 1))
        diffs = [float((x - y).norm() / x.norm()) for x, y in zip(g, h)]
        print("check", first, second, a.tolist(), b.tolist(), diffs, flush=True)
        assert torch.equal(a, b)
        if i:
            sums[0].append(first)
            sums[1].append(second)
    print("median", *[torch.tensor(x).median().item() for x in sums])


def train():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == 8
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    torch.manual_seed(TRAIN["seed"])
    j = Joint()
    starts = [s[1] for s in j.states]
    assert starts[0] == starts[1], starts
    best = [s[2] for s in j.states]
    vals = [
        [
            (SOURCES.index(row["source"]), p.article(row))
            for row in raw("val")[rank::world]
        ]
        for p in j.pairs
    ]
    logs = (
        [
            (Path("single-pass-v1/logs") / (k + ".log")).open("a", buffering=1)
            for k in KEYS
        ]
        if rank == 0
        else []
    )
    steps = TRAIN["steps"]
    warm = TRAIN["warmup_steps"]
    begin = time.monotonic()
    for step in range(starts[0], steps):
        peak, floor = TRAIN["peak_lr"], TRAIN["final_lr"]
        lr = (
            peak * (step + 1) / warm
            if step < warm
            else floor
            + (peak - floor)
            * (1 + math.cos(math.pi * (step - warm + 1) / (steps - warm)))
            / 2
        )
        for opt in j.opts:
            opt.zero_grad(set_to_none=True)
            for group in opt.param_groups:
                group["lr"] = lr
        ids = j.corpus.indices(step, rank, TRAIN["global_batch"])
        batches = [ids[i : i + 8] for i in range(0, len(ids), 8)]
        total = torch.zeros(2, device="cuda")
        for batch in batches:
            total += j.micro(j.corpus.batch(batch, "cuda"), 1 / len(batches))
        norms = []
        for p, opt in zip(j.pairs, j.opts):
            for par in p.m.parameters():
                dist.all_reduce(par.grad, op=dist.ReduceOp.AVG)
            norms.append(
                torch.nn.utils.clip_grad_norm_(
                    p.m.parameters(), TRAIN["grad_clip"], error_if_nonfinite=True
                )
            )
            opt.step()
        n = step + 1
        if n % 16 == 0:
            dist.all_reduce(total, op=dist.ReduceOp.AVG)
            if rank == 0:
                for k, log in enumerate(logs):
                    print("train", n, total[k].item(), norms[k].item(), file=log)
                print("timing", n, time.monotonic() - begin, flush=True)
        if n % 64 == 0 or n == steps:
            for k, p in enumerate(j.pairs):
                counts = torch.zeros(
                    len(SOURCES), 2, device="cuda", dtype=torch.float64
                )
                with torch.no_grad():
                    for source, article in vals[k]:
                        counts[source, 0] += p.objective(article, p.m)
                        counts[source, 1] += 1
                        j.capture[k] = None
                dist.all_reduce(counts)
                if rank == 0:
                    avg = (counts[:, 0] / counts[:, 1]).mean().item()
                    print("val", n, avg, file=logs[k])
                    root, _, _, cfg = j.states[k]
                    if avg < best[k]:
                        best[k] = avg
                        atomic_save(
                            dict(bridge=p.m.state_dict(), step=n, mean=avg),
                            root / "best.pt",
                        )
                    atomic_save(
                        dict(
                            bridge=p.m.state_dict(),
                            optim=j.opts[k].state_dict(),
                            step=n,
                            best=best[k],
                            config=cfg,
                        ),
                        root / "latest.pt",
                    )
            dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    train()
