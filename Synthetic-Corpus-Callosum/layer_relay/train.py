"""Stream reader windows through a shared pair of frozen decoder stacks."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from itertools import islice
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import __version__ as hf_version

from .alignment import load_aligner
from .artifacts import binding, digest, load_bridge, make_bridge, save_bridge
from .engine import FrozenPair, enable_strict


def rows(path, aligner, offset=0, objective="response"):
    with path.open("rb") as stream:
        stream.seek(offset)
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(
                    "Insufficient input windows. Supply more data or reduce steps"
                )
            row = json.loads(line)
            prepared = isinstance(row, dict) and set(row) == {
                "reader",
                "donor",
                "ends",
                "valid",
            }
            if prepared:
                if not hasattr(aligner, "valid"):
                    raise ValueError("A prepared plan requires a pinned tokenizer pair")
                plan = row
                row = {"ids": plan["reader"]}
            if not isinstance(row, dict) or set(row) - {"text", "ids", "boundary"}:
                raise ValueError(
                    "Unsupported row fields. Use data local or a prepared plan adapter"
                )
            if ("ids" in row) == ("text" in row):
                raise ValueError("Each row must have exactly one of text or ids")
            ids = row["ids"] if "ids" in row else aligner.encode(row["text"])
            if (
                not isinstance(ids, list)
                or not ids
                or any(type(i) is not int for i in ids)
            ):
                raise ValueError("Expected a nonempty array of integer reader IDs")
            donor, ends = aligner.plan(ids)
            boundary = row.get("boundary", len(ids) - 1)
            if type(boundary) is not int or not 0 <= boundary < len(ids):
                raise ValueError("Invalid last prompt index")
            positions = boundary + 1 if objective == "prefix" else len(ids)
            if hasattr(aligner, "valid"):
                valid = aligner.valid(ids, "boundary" in row)
                if prepared and (
                    plan["donor"] != donor
                    or plan["ends"] != ends
                    or plan["valid"] != list(valid)
                ):
                    raise ValueError(
                        "Prepared plan differs from recomputed causal alignment"
                    )
                positions = tuple(i for i in valid if i < positions)
                if not positions:
                    raise ValueError("No supervised tokens")
                if len(positions) == len(ids):
                    positions = len(ids)
            yield (donor, ids, ends, positions), stream.tell()


def count(positions):
    return len(positions) if isinstance(positions, tuple) else positions


def batches(samples, size):
    """Group equal shapes within one local batch, without padding or truncating."""
    buckets = defaultdict(list)
    for a, b, ends, positions in samples:
        buckets[len(a), len(b), positions].append((a, b, ends))
    for (_, _, positions), group in buckets.items():
        for i in range(0, len(group), size):
            yield (
                positions,
                tuple(
                    torch.tensor(col, dtype=torch.long)
                    for col in zip(*group[i : i + size])
                ),
            )


def initialize(widths, ranks, parent):
    if parent is not None:
        if not isinstance(parent, torch.nn.Linear):
            raise ValueError("SVD initialization requires a full affine parent")
        if any(r is not None for r in ranks):
            u, s, vh = torch.linalg.svd(
                parent.weight.detach().double(), full_matrices=False
            )
    models = []
    with torch.no_grad():
        for rank in ranks:
            model = make_bridge(*widths, rank)
            if parent is not None and rank is None:
                model.load_state_dict(parent.state_dict())
            elif parent is not None:
                root = s[:rank].sqrt()
                model[0].weight.copy_(root[:, None] * vh[:rank])
                model[1].weight.copy_(u[:, :rank] * root)
                model[1].bias.copy_(parent.bias)
            models.append(model)
    return models


@contextmanager
def writer(output, worker):
    if worker:
        yield
        return
    import fcntl

    output.mkdir(exist_ok=True, parents=True)
    with (output / ".relay.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another trainer owns this directory") from exc
        yield


def run(args, worker=0, world=1):
    torch.manual_seed(args.seed)
    ranks = [None if x == "full" else int(x) for x in args.ranks.split(",")]
    if (
        len(set(ranks)) != len(ranks)
        or min(args.steps, args.batch, args.microbatch, args.save_every, args.chunk) < 1
    ):
        raise ValueError("Use unique ranks and positive batch, step and chunk sizes")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Invalid learning rate")
    paths = [args.donor, args.reader]
    from .architectures import load_model

    aligner = load_aligner(*paths, mode=args.mode)
    devices = [args.donor_device or args.device, args.device]
    models = [
        load_model(
            p,
            dtype=getattr(torch, args.dtype),
            attn_implementation="sdpa",
            use_safetensors=True,
        )
        for p in paths
    ]
    meta = binding(*models, aligner)
    meta.update(donor_cut=args.donor_cut, reader_cut=args.reader_cut)
    parent = None
    if args.parent:
        parent, info = load_bridge(args.parent, *models, aligner)
        if any(info[k] != meta[k] for k in ("donor_cut", "reader_cut")):
            raise ValueError("Parent cut mismatch")
    pair = FrozenPair(
        *models,
        args.donor_cut,
        args.reader_cut,
        checkpoint_suffix=args.checkpoint_suffix,
    )
    del models
    # Bind the complete snapshots on CPU. Keep multimodal towers and discarded
    # donor blocks off the accelerator. The suffix shares the teacher's weights.
    pair.to(args.device, args.donor_device)
    recipe = dict(
        **meta,
        ranks=ranks,
        objective=args.objective,
        data_sha256=digest(args.data),
        batch=args.batch,
        parent_sha256=digest(args.parent) if args.parent else None,
        seed=args.seed,
        microbatch=args.microbatch,
        lr=args.lr,
        chunk=args.chunk,
        world=world,
        dtype=args.dtype,
        autotune=args.autotune,
        cuda_graph=args.cuda_graph,
        checkpoint_suffix=args.checkpoint_suffix,
        torch_version=str(torch.__version__),
        transformers_version=hf_version,
        device_types=[torch.device(d).type for d in devices],
    )
    if world > 1:
        identities = [None] * world
        dist.all_gather_object(identities, recipe)
        if any(r != recipe for r in identities):
            raise ValueError("Workers disagree about training inputs or recipe")
    args.output.mkdir(exist_ok=True, parents=True)
    latest = args.output / "latest.pt"
    if not args.resume and worker == 0:
        with (args.output / "recipe.json").open("x") as f:
            json.dump(recipe, f, indent=2)
    bridges = [
        m.to(pair.reader_device) for m in initialize(meta["dimensions"], ranks, parent)
    ]
    params = [p for m in bridges for p in m.parameters()]
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim == n], "weight_decay": wd}
            for n, wd in ((2, 0.01), (1, 0.0))
        ],
        lr=args.lr,
        foreach=False,
    )
    tuning = [None] * world
    start = offset = 0
    if args.resume:
        ck = torch.load(latest, weights_only=True, map_location="cpu")
        ck["recipe"].setdefault("alignment_profile", "generic")
        if ck["recipe"] != recipe or len(ck["states"]) != len(bridges):
            raise ValueError(
                "Resume requires the original recipe, backbones and input bytes"
            )
        start, offset = ck["step"], ck["offset"]
        for m, state in zip(bridges, ck["states"]):
            m.load_state_dict(state)
        opt.load_state_dict(ck["optimizer"])
        if [g["weight_decay"] for g in opt.param_groups] != [0.01, 0.0]:
            raise ValueError("Unexpected restored weight decay")
        tuning = ck["tuning"]
        if tuning[worker]:
            a, b, positions, selected = tuning[worker]
            pair._tuned[
                torch.Size(a),
                torch.Size(b),
                tuple(map(id, bridges)),
                args.chunk,
                positions,
            ] = selected
        del ck
    if world > 1:
        for parameter in params:
            dist.broadcast(parameter.detach(), src=0)
    if start >= args.steps:
        raise ValueError("--steps must exceed the restored step")
    stream = rows(args.data, aligner, offset, args.objective)
    for step in range(start + 1, args.steps + 1):
        records = list(islice(stream, args.batch * world))
        offset = records[-1][1]
        total = sum(count(row[3]) for row, _ in records)
        local = [row for row, _ in records[worker::world]]
        opt.zero_grad(set_to_none=True)
        losses = torch.zeros(
            len(bridges), dtype=torch.float64, device=pair.reader_device
        )
        for j, (positions, batch) in enumerate(batches(local, args.microbatch)):
            scale = count(positions) * len(batch[1]) / total
            if args.autotune and step == 1 and j == 0:
                verdict = pair.autotune(
                    *batch,
                    bridges,
                    args.chunk,
                    scale=scale,
                    positions=positions,
                    cuda_graph=args.cuda_graph,
                )
                plan = (
                    list(batch[0].shape),
                    list(batch[1].shape),
                    positions,
                    verdict["selected"],
                )
                if world > 1:
                    dist.all_gather_object(tuning, plan)
                else:
                    tuning[worker] = plan
                print(json.dumps(dict(worker=worker, tuning=verdict)), flush=True)
            values = pair.backward(
                *batch, bridges, args.chunk, scale=scale, positions=positions
            )
            losses += (
                torch.as_tensor(values, device=losses.device, dtype=losses.dtype)
                * scale
            )
        if world > 1:
            for p in params:
                dist.all_reduce(p.grad)
            dist.all_reduce(losses)
        if not torch.isfinite(losses).all():
            raise ArithmeticError("Nonfinite training loss")
        for m in bridges:
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if worker == 0:
            print(
                json.dumps(
                    dict(step=step, kl=losses.tolist(), ranks=ranks, tokens=total)
                ),
                flush=True,
            )
            if step % args.save_every == 0 or step == args.steps:
                for m, rank in zip(bridges, ranks):
                    save_bridge(
                        args.output / f"r{rank or 'full'}-{step}.safetensors",
                        m,
                        dict(recipe, rank=rank, step=step),
                    )
                tmp = latest.with_suffix(".tmp")
                torch.save(
                    dict(
                        tuning=tuning,
                        recipe=recipe,
                        step=step,
                        offset=offset,
                        states=[m.state_dict() for m in bridges],
                        optimizer=opt.state_dict(),
                    ),
                    tmp,
                )
                tmp.replace(latest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for role in ("donor", "reader"):
        p.add_argument("--" + role, required=True)
        p.add_argument("--" + role + "-cut", type=int, required=True)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--parent", type=Path)
    p.add_argument("--objective", choices=["prefix", "response"], default="response")
    p.add_argument(
        "--mode", choices=["auto", "shared_ids", "causal_pieces"], default="auto"
    )
    p.add_argument("--ranks", default="full")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    p.add_argument("--device", default="cpu")
    p.add_argument("--donor-device")
    p.add_argument("--lr", type=float, default=2e-4)
    for key, default in dict(
        steps=1, batch=1, microbatch=1, chunk=16, save_every=256, seed=1402
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    for flag in ("resume", "autotune", "checkpoint-suffix", "cuda-graph"):
        p.add_argument("--" + flag, action="store_true")
    args = p.parse_args()
    if args.cuda_graph:
        if torch.device(args.device).type != "cuda":
            p.error("--cuda-graph requires a CUDA reader")
        args.autotune = True
    enable_strict()
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world == 1:
        with writer(args.output, 0):
            return run(args)
    if args.donor_device or args.device not in ("cpu", "cuda"):
        p.error("torchrun requires --device cpu or cuda, without --donor-device")
    if args.device == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
    try:
        with writer(args.output, dist.get_rank()):
            run(args, dist.get_rank(), world)
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
