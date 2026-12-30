"""Eight-GPU continuation of the frozen-model SCC KL bridge."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForCausalLM

import base_kl as exp
from diverse_relay import Relay
from long_relay import SOURCES, raw

LENGTH = 512
GLOBAL = 192
LOCAL = 24
MICRO = 8
TAIL = 16
TOTAL = 4096
WARMUP = 128
PEAK = 1e-4
FLOOR = 1e-5
CYCLE = (
    "zhwiki",
    "zhweb",
    "enwiki",
    "enweb",
    "zhwiki",
    "zhweb",
    "news",
    "stories",
    "zhwiki",
    "zhweb",
    "enwiki",
    "enweb",
    "zhwiki",
    "zhweb",
    "news",
    "enweb",
)


class Corpus:
    def __init__(self, root):
        self.data = {s: np.load(root / f"{s}.npy", mmap_mode="r") for s in SOURCES}
        self.state = {}
        assert all(x.ndim == 2 and x.shape[1] == LENGTH for x in self.data.values())

    def positions(self, source, start, count):
        length = len(self.data[source])
        while count:
            epoch, position = divmod(start, length)
            key = (source, epoch)
            if source not in self.state or self.state[source][0] != epoch:
                seed = 4319 + 100003 * epoch + SOURCES.index(source)
                self.state[source] = (
                    epoch,
                    np.random.default_rng(seed).permutation(length),
                )
            take = min(count, length - position)
            yield from self.state[source][1][position : position + take]
            count -= take
            start += take

    def indices(self, step, rank, global_batch):
        local = global_batch // 8
        order = CYCLE * (global_batch // len(CYCLE))
        prior = order[: rank * local]
        shard = order[rank * local : (rank + 1) * local]
        offsets = {
            s: iter(
                self.positions(
                    s, step * order.count(s) + prior.count(s), shard.count(s)
                )
            )
            for s in SOURCES
        }
        return [(s, next(offsets[s])) for s in shard]

    def batch(self, indices, device):
        ids = np.stack([self.data[s][i] for s, i in indices])
        return torch.from_numpy(ids).to(device=device, dtype=torch.long)


def lr_at(i, total=TOTAL):
    if i < WARMUP:
        return PEAK * (i + 1) / WARMUP
    t = (i - WARMUP + 1) / (total - WARMUP)
    return FLOOR + (PEAK - FLOOR) * (1 + math.cos(math.pi * t)) / 2


def load(name, device):
    return (
        AutoModelForCausalLM.from_pretrained(
            name,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": device},
        )
        .eval()
        .requires_grad_(False)
    )


def target_pair(a, b, ids):
    with torch.no_grad():
        h = exp.lower(a, ids, 3)
        target = b(ids, use_cache=False, logits_to_keep=TAIL).logits.float()
    return h, target


def objective(a, b, bridge, ids):
    h, target = target_pair(a, b, ids)
    return exp.kl(exp.split_logits(b, bridge(h), 3, TAIL), target)


@torch.no_grad()
def validation(a, b, m, rank, device, heldout):
    tot = torch.zeros((len(SOURCES), 2), device=device, dtype=torch.float64)
    for j, s in enumerate(SOURCES):
        docs = [r for i, r in enumerate(heldout) if r["source"] == s and i % 8 == rank]
        if docs:
            ids = torch.tensor([r["ids"] for r in docs], device=device)
            total = 0.0
            for x in ids.split(MICRO):
                total += objective(a, b, m, x).double() * len(x)
            tot[j, 0] = total
            tot[j, 1] = len(ids)
    dist.all_reduce(tot)
    assert bool((tot[:, 1] > 0).all())
    scores = (tot[:, 0] / tot[:, 1]).tolist()
    return dict(zip(SOURCES, scores))


def atomic_save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def metadata(corpus_manifest):
    return dict(
        stages=["Qwen3-8B-Base:block3", "Qwen3-4B-Base:block3"],
        width=1536,
        init="long-relay-w1536-0.0003.pt",
        length=LENGTH,
        global_batch=GLOBAL,
        microbatch=MICRO,
        world_size=8,
        steps=TOTAL,
        warmup=WARMUP,
        peak_lr=PEAK,
        final_lr=FLOOR,
        weight_decay_matrix=0.01,
        weight_decay_other=0.0,
        supervised_positions=TAIL,
        quota={s: GLOBAL // len(CYCLE) * CYCLE.count(s) for s in SOURCES},
        corpus_sha256=hashlib.sha256(corpus_manifest).hexdigest(),
    )


@torch.no_grad()
def procrustes(a, b, corpus, rank, device):
    # Aligned calibration pairs come exclusively from the existing training pool.
    indices = [(source, i) for source in SOURCES for i in range(rank, 256, 8)]
    sx = torch.zeros(4096, device=device, dtype=torch.float64)
    sy = torch.zeros(2560, device=device, dtype=torch.float64)
    cross = torch.zeros((2560, 4096), device=device, dtype=torch.float64)
    energy = torch.zeros(2, device=device, dtype=torch.float64)
    for start in range(0, len(indices), MICRO):
        ids = corpus.batch(indices[start : start + MICRO], device)
        x = exp.lower(a, ids, 3)[:, ::8].flatten(0, 1).double()
        y = exp.lower(b, ids, 3)[:, ::8].flatten(0, 1).double()
        sx += x.sum(0)
        sy += y.sum(0)
        cross += y.T @ x
        energy += torch.stack((x.square().sum(), y.square().sum()))
    for statistic in (sx, sy, cross, energy):
        dist.reduce(statistic, dst=0)
    if rank != 0:
        return None
    n = len(indices) * 8 * (LENGTH // 8)
    centered = cross - torch.outer(sy, sx) / n
    scale = ((energy[1] - sy.dot(sy) / n) / (energy[0] - sx.dot(sx) / n)).sqrt()
    u, s, vh = torch.linalg.svd(centered.float(), full_matrices=False, driver="gesvd")
    weight = scale.float() * (u @ vh)
    bias = sy.float() / n - weight @ (sx.float() / n)
    exp.emit(
        "linear_init",
        pairs=n,
        scale=scale.item(),
        cross_rank=int(
            (s > s[0] * max(centered.shape) * torch.finfo(s.dtype).eps).sum()
        ),
        output_rank=weight.shape[0],
        parameters=weight.numel() + bias.numel(),
    )
    return {"linear.weight": weight, "linear.bias": bias}


@torch.no_grad()
def teacher_cache(b, corpus, rank, device, out):
    if rank == 0:
        ready = (out / "teacher-ready").exists()
    flag = torch.tensor(int(rank == 0 and ready), device=device)
    dist.broadcast(flag, src=0)
    if not flag.item():
        for source, data in corpus.data.items():
            path = out / f"teacher-{source}.npy"
            if rank == 0:
                np.lib.format.open_memmap(
                    path,
                    mode="w+",
                    dtype=np.uint16,
                    shape=(len(data), TAIL, b.config.hidden_size),
                )
            dist.barrier()
            store = np.load(path, mmap_mode="r+")
            start = len(data) * rank // 8
            end = len(data) * (rank + 1) // 8
            for i in range(start, end, MICRO):
                ids = corpus.batch(
                    [(source, j) for j in range(i, min(i + MICRO, end))], device
                )
                hidden = (
                    b.model(ids, use_cache=False)
                    .last_hidden_state[:, -TAIL:]
                    .contiguous()
                )
                if i == start and source == SOURCES[0]:
                    assert torch.equal(
                        b.lm_head(hidden),
                        b(ids, use_cache=False, logits_to_keep=TAIL).logits,
                    )
                store[i : i + len(ids)] = hidden.view(torch.uint16).cpu().numpy()
            store.flush()
            dist.barrier()
            if rank == 0:
                exp.emit("teacher_cached", source=source, examples=len(data))
        if rank == 0:
            (out / "teacher-ready").touch()
    dist.barrier()
    return {
        source: np.load(out / f"teacher-{source}.npy", mmap_mode="r")
        for source in SOURCES
    }


def main(args):
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 8
    global_batch, total = (256, 10000) if args.linear else (GLOBAL, TOTAL)
    accum = global_batch // 8 // MICRO
    torch.set_num_threads(2)
    torch.manual_seed(811)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device)
    a = load("Qwen3-8B-Base", device)
    b = load("Qwen3-4B-Base", device)
    root = Path(args.corpus)
    manifest = (root / "READY.json").read_bytes()
    corpus = Corpus(root)
    heldout = raw("val")
    m = Relay("linear" if args.linear else "mlp", 1536).to(device)
    c = metadata(manifest)
    if args.linear:
        c.update(
            width=None,
            init="procrustes",
            global_batch=global_batch,
            steps=total,
            quota={s: global_batch // len(CYCLE) * CYCLE.count(s) for s in SOURCES},
            teacher_cache="bf16_final_norm_v1",
        )
    if args.smoke:
        c["steps"] = 2
        c["warmup"] = 2
    out = Path(args.run)
    out.mkdir(exist_ok=True)
    save = out / "latest.pt"
    step, best = 0, float("inf")
    if save.exists():
        state = torch.load(save, map_location="cpu", weights_only=True)
        assert state["config"] == c, "Cannot resume mismatched corpus or recipe"
        m.load_state_dict(state["bridge"])
        step, best = state["step"], state["best"]
    elif args.linear:
        state = procrustes(a, b, corpus, rank, device)
        if rank == 0:
            m.load_state_dict(state)
        del state
    else:
        m.load_state_dict(torch.load(c["init"], map_location="cpu", weights_only=True))
    ddp = DistributedDataParallel(m, device_ids=[local], broadcast_buffers=False)
    weights = [p for p in m.parameters() if p.ndim >= 2]
    biases = [p for p in m.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            dict(params=weights, weight_decay=0.01),
            dict(params=biases, weight_decay=0.0),
        ],
        lr=PEAK,
        fused=True,
    )
    if save.exists():
        opt.load_state_dict(state["optim"])
        del state
    if rank == 0:
        (out / "config.json").write_text(json.dumps(c, indent=2) + "\n")
        exp.emit("heavy_setup", start=step, config=c, pool=json.loads(manifest))
    teachers = (
        teacher_cache(b, corpus, rank, device, out)
        if args.linear and not args.smoke
        else None
    )
    begin = time.monotonic()
    initial_step = step
    for i in range(step, c["steps"]):
        lr = PEAK * (i + 1) / 2 if args.smoke else lr_at(i, total)
        for group in opt.param_groups:
            group["lr"] = lr
        indices = corpus.indices(i, rank, global_batch)
        batch = corpus.batch(indices, device)
        opt.zero_grad(set_to_none=True)
        running = 0.0
        for j, ids in enumerate(batch.split(MICRO)):
            with ddp.no_sync() if j + 1 < accum else nullcontext():
                if teachers is None:
                    loss = objective(a, b, ddp, ids) / accum
                else:
                    slices = indices[j * MICRO : (j + 1) * MICRO]
                    hidden = np.stack(
                        [teachers[source][index] for source, index in slices]
                    )
                    with torch.no_grad():
                        h = exp.lower(a, ids, 3)
                        target = b.lm_head(
                            torch.from_numpy(hidden).to(device).view(torch.bfloat16)
                        ).float()
                    loss = exp.kl(exp.split_logits(b, ddp(h), 3, TAIL), target) / accum
                loss.backward()
            running += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        now = i + 1
        if now <= 8 or now % 16 == 0:
            stats = torch.stack((running, norm.float()))
            dist.all_reduce(stats, op=dist.ReduceOp.AVG)
            assert bool(torch.isfinite(stats).all()), stats
            if rank == 0:
                seconds = time.monotonic() - begin
                exp.emit(
                    "heavy_train",
                    step=now,
                    lr=lr,
                    kl=stats[0].item(),
                    grad_norm=stats[1].item(),
                    tokens=now * global_batch * LENGTH,
                    tokens_per_second=(now - initial_step)
                    * global_batch
                    * LENGTH
                    / seconds,
                )
        check = now in (1, 16, 32) or now % 64 == 0 or now == c["steps"]
        if check:
            scores = validation(a, b, m, rank, device, heldout)
            avg = sum(scores.values()) / len(scores)
            if rank == 0:
                exp.emit("heavy_val", step=now, mean=avg, by_source=scores)
                if avg < best:
                    best = avg
                    atomic_save(
                        dict(bridge=m.state_dict(), step=now, mean=avg), out / "best.pt"
                    )
        if now in (1, 16, 32) or now % 128 == 0 or now == c["steps"]:
            if rank == 0:
                atomic_save(
                    dict(
                        bridge=m.state_dict(),
                        optim=opt.state_dict(),
                        step=now,
                        best=best,
                        config=c,
                    ),
                    save,
                )
                exp.emit("heavy_checkpoint", step=now, path=str(save))
            dist.barrier()
    if rank == 0:
        exp.emit(
            "heavy_done",
            steps=c["steps"],
            tokens=c["steps"] * global_batch * LENGTH,
            best=best,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="heavy-relay-w1536-v1")
    p.add_argument("--corpus", default="heavy-relay-corpus")
    p.add_argument("--linear", action="store_true")
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())
