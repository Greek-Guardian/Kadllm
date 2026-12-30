"""Balanced large-batch relay distillation with schedule and architecture sweeps."""

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

import base_kl as exp
from base_kl_grid import calibrate

WARMUP = 4
GLOBAL = 128
TAIL = 16
SOURCES = ("enwiki", "zhwiki", "news", "zhweb")


def rotary(x, start):
    width = x.shape[-1]
    pos = torch.arange(start, start + x.shape[-2], device=x.device, dtype=torch.float32)
    inv = 10000.0 ** (
        -torch.arange(0, width, 2, device=x.device, dtype=torch.float32) / width
    )
    phase = pos[:, None] * inv
    cos, sin = phase.cos().to(x), phase.sin().to(x)
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class TemporalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(512)
        self.qkv = nn.Linear(512, 1536)
        self.out = nn.Linear(512, 512)
        self.ff = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 1024), nn.GELU(), nn.Linear(1024, 512)
        )

    def forward(self, x, cache=None):
        b, t, _ = x.shape
        q, k, v = (
            self.qkv(self.norm(x)).view(b, t, 3, 8, 64).permute(2, 0, 3, 1, 4).unbind(0)
        )
        past = 0 if cache is None else cache[0].shape[-2]
        q, k = rotary(q, past), rotary(k, past)
        if cache is not None:
            assert t == 1
            k = torch.cat((cache[0], k), dim=-2)
            v = torch.cat((cache[1], v), dim=-2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, 512))
        return x + self.ff(x), (k, v)


class Relay(nn.Module):
    def __init__(self, kind, width=768):
        super().__init__()
        self.kind = kind
        self.linear = nn.Linear(4096, 2560)
        self.branch = None
        if kind == "mlp":
            self.branch = nn.Sequential(
                nn.LayerNorm(4096),
                nn.Linear(4096, width),
                nn.GELU(),
                nn.Linear(width, 2560),
            )
        if kind == "transformer":
            self.proj = nn.Sequential(
                nn.LayerNorm(4096), nn.Linear(4096, 512), nn.GELU()
            )
            self.layers = nn.ModuleList([TemporalBlock(), TemporalBlock()])
            self.branch = nn.Linear(512, 2560)
        if self.branch is not None:
            output = self.branch[-1] if kind == "mlp" else self.branch
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)

    def run(self, h, caches=None):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = h.float()
            output = self.linear(x)
            if self.kind == "linear":
                return output, None
            if self.kind == "mlp":
                return output + self.branch(x), None
            x = self.proj(x)
            updated = []
            for i, block in enumerate(self.layers):
                x, kv = block(x, None if caches is None else caches[i])
                updated.append(kv)
            return output + self.branch(x), updated

    def forward(self, h):
        return self.run(h)[0]

    def streaming(self):
        cache = None

        def forward(h):
            nonlocal cache
            output, cache = self.run(h, cache)
            return output

        return forward


@torch.inference_mode()
def build_cache():
    a, b, tok = exp.load_models()
    raw = [
        json.loads(l) for l in Path("diverse-relay-data.jsonl").read_text().splitlines()
    ]
    rows = [r for r in raw if r["split"] != "test"]
    init_ids = exp.documents(tok, "train", 8, 17)[:, : exp.LENGTH]
    initial = calibrate(a, b, init_ids, 3, 3).linear.state_dict()
    torch.save({k: v.cpu() for k, v in initial.items()}, "diverse-relay-init.pt")
    hs, targets = [], []
    for i in range(0, len(rows), 8):
        ids = torch.tensor([r["ids"] for r in rows[i : i + 8]], device="cuda")
        hs.append(exp.lower(a, ids, 3).cpu())
        targets.append(b(ids, use_cache=False, logits_to_keep=TAIL).logits.cpu())
        if i % 64 == 0:
            exp.emit("cache", done=min(i + 8, len(rows)), total=len(rows))
    data = dict(
        h=torch.cat(hs),
        target=torch.cat(targets),
        meta=[(r["source"], r["split"], r["id"]) for r in rows],
    )
    torch.save(data, "diverse-relay-cache.tmp")
    Path("diverse-relay-cache.tmp").replace("diverse-relay-cache.pt")
    exp.emit(
        "cached",
        n=len(rows),
        h=list(data["h"].shape),
        target=list(data["target"].shape),
    )


def schedule(step, steps):
    if step < WARMUP:
        return (step + 1) / WARMUP
    ratio = (step - WARMUP + 1) / (steps - WARMUP)
    return 0.10 + 0.90 * (1 + math.cos(math.pi * ratio)) / 2


def batch_indices(pool, seed):
    rng = random.Random(seed)
    groups = {s: rng.sample(pool[s], GLOBAL // len(SOURCES)) for s in SOURCES}
    merged = [idx for step in zip(*(groups[s] for s in SOURCES)) for idx in step]
    return merged


def loss(b, model, cache, idx):
    h = cache["h"][idx].cuda()
    target = cache["target"][idx].cuda().float()
    student = exp.split_logits(b, model(h), 3, TAIL)
    return exp.kl(student, target)


@torch.no_grad()
def val(b, model, cache, micro):
    groups = {
        s: [
            i
            for i, (name, split, _) in enumerate(cache["meta"])
            if name == s and split == "val"
        ]
        for s in SOURCES
    }
    scores = {}
    for s, indices in groups.items():
        scores[s] = sum(
            loss(b, model, cache, indices[i : i + micro]).item()
            * len(indices[i : i + micro])
            for i in range(0, len(indices), micro)
        ) / len(indices)
    return scores


def train(args):
    torch.manual_seed(402)
    b = (
        AutoModelForCausalLM.from_pretrained(
            "Qwen3-4B-Base",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cuda"},
        )
        .eval()
        .requires_grad_(False)
    )
    cache = torch.load(
        "diverse-relay-cache.pt", map_location="cpu", mmap=True, weights_only=True
    )
    bridge = Relay(args.kind, args.width).cuda()
    bridge.linear.load_state_dict(
        torch.load("diverse-relay-init.pt", weights_only=True)
    )
    pool = {
        s: [
            i
            for i, (name, split, _) in enumerate(cache["meta"])
            if name == s and split == "train"
        ]
        for s in SOURCES
    }
    base = val(b, bridge, cache, args.micro)
    opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, weight_decay=0.0)
    best = float("inf")
    exp.emit(
        "setup",
        kind=args.kind,
        peak_lr=args.lr,
        warmup=WARMUP,
        steps=args.steps,
        global_batch=GLOBAL,
        micro=args.micro,
        width=args.width,
        params=sum(p.numel() for p in bridge.parameters()),
        weight_decay=0.0,
        initial=base,
    )
    for step in range(args.steps):
        idx = batch_indices(pool, 10021 + step)
        opt.zero_grad(set_to_none=True)
        lr = args.lr * schedule(step, args.steps)
        for group in opt.param_groups:
            group["lr"] = lr
        train_loss = 0.0
        for i in range(0, GLOBAL, args.micro):
            part = idx[i : i + args.micro]
            objective = loss(b, bridge, cache, part) * (len(part) / GLOBAL)
            objective.backward()
            train_loss += objective.item()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        exp.emit("train", kind=args.kind, step=step + 1, lr=lr, loss=train_loss)
        if (step + 1) % 4 == 0 or step == args.steps - 1:
            scores = val(b, bridge, cache, args.micro)
            avg = sum(scores.values()) / len(scores)
            exp.emit(
                "val",
                kind=args.kind,
                step=step + 1,
                mean=avg,
                by_source=scores,
                peak_lr=args.lr,
            )
            if avg < best:
                best = avg
                tag = "" if args.width == 768 else f"-w{args.width}"
                torch.save(
                    bridge.state_dict(), f"diverse-{args.kind}-{args.lr:g}{tag}.pt"
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("cache", "linear", "mlp", "transformer"))
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--width", type=int, default=768)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    if args.kind == "cache":
        build_cache()
    else:
        train(args)


if __name__ == "__main__":
    main()
