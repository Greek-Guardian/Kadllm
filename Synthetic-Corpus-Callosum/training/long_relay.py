"""Long-budget frozen-model KL, width/LR sweep and refreshed replay."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from transformers import AutoModelForCausalLM

import base_kl as exp
from diverse_relay import Relay, loss as native_loss
from relay_replay import loss as replay_loss

SOURCES = ("enwiki", "zhwiki", "news", "zhweb", "enweb", "stories")
# Two Chinese sources contribute half of every actual update.
CYCLE = ("enwiki", "zhwiki", "news", "zhweb", "enweb", "zhwiki", "stories", "zhweb")
GLOBAL, TAIL, WARMUP = 192, 16, 8
MICRO = 8
UPDATES = 96
REPLAY_STEPS = 32
REFRESH = 8
LRS = (1e-4, 3e-4)
WIDTHS = (768, 1536, 3072)


def emit(stage, **payload):
    exp.emit(stage, **payload)


def raw(split):
    return [
        r
        for l in Path("long-relay-data.jsonl").read_text().splitlines()
        if (r := json.loads(l))["split"] == split
    ]


def frozen_b():
    return (
        AutoModelForCausalLM.from_pretrained(
            "Qwen3-4B-Base",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cuda"},
        )
        .eval()
        .requires_grad_(False)
    )


def atomic_save(obj, name):
    tmp = Path(f"{name}.tmp")
    torch.save(obj, tmp)
    tmp.replace(name)


@torch.inference_mode()
def cache_stage():
    a, b, _ = exp.load_models()
    train = raw("train")
    calib = [r for s in SOURCES for r in [r for r in train if r["source"] == s][:8]]
    lookup = {(r["source"], r["id"]) for r in calib}
    rows = [r for r in train if (r["source"], r["id"]) not in lookup] + raw("val")
    ids = torch.tensor([r["ids"] for r in calib], device="cuda")
    hs = []
    bs = []
    for i in range(0, len(ids), 8):
        xs = ids[i : i + 8]
        hs.append(exp.lower(a, xs, 3)[:, ::16].flatten(0, 1).float().cpu())
        bs.append(exp.lower(b, xs, 3)[:, ::16].flatten(0, 1).float().cpu())
    init = exp.initialize(torch.cat(hs), torch.cat(bs))
    atomic_save(
        {k: v.cpu() for k, v in init.linear.state_dict().items()}, "long-relay-init.pt"
    )
    acts, teacher = [], []
    for i in range(0, len(rows), 8):
        x = torch.tensor([r["ids"] for r in rows[i : i + 8]], device="cuda")
        acts.append(exp.lower(a, x, 3).cpu())
        teacher.append(b(x, use_cache=False, logits_to_keep=TAIL).logits.cpu())
        if i % 256 == 0:
            emit("cache_progress", done=min(i + 8, len(rows)), total=len(rows))
    atomic_save(
        dict(
            h=torch.cat(acts),
            target=torch.cat(teacher),
            meta=[(r["source"], r["split"], r["id"]) for r in rows],
        ),
        "long-relay-cache.pt",
    )
    emit(
        "cache_ready",
        train=len(rows) - len(raw("val")),
        val=len(raw("val")),
        calibration=len(calib),
        calibration_positions=len(torch.cat(hs)),
    )


def groups(cache, split):
    return {
        s: [
            i
            for i, (name, t, _) in enumerate(cache["meta"])
            if name == s and t == split
        ]
        for s in SOURCES
    }


def batch_indices(pool, n, seed):
    rng = random.Random(seed)
    values = {}
    for s in SOURCES:
        amount = n // len(CYCLE) * CYCLE.count(s)
        values[s] = iter(rng.sample(pool[s], amount))
    return [next(values[s]) for s in CYCLE * (n // len(CYCLE))]


def cosine(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    fraction = (step - warmup + 1) / (total - warmup)
    return 0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2


@torch.no_grad()
def val(b, m, cache):
    scores = {}
    for s, ix in groups(cache, "val").items():
        scores[s] = sum(
            native_loss(b, m, cache, ix[j : j + MICRO]).item() * len(ix[j : j + MICRO])
            for j in range(0, len(ix), MICRO)
        ) / len(ix)
    return scores


def step_update(b, m, opt, items, lr):
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    output = {}
    for kind, cache, indices in items:
        total = 0.0
        for i in range(0, len(indices), MICRO):
            sub = indices[i : i + MICRO]
            objective = (
                native_loss(b, m, cache, sub)
                if kind == "real"
                else replay_loss(b, m, cache, sub, True)
            )
            (objective * (len(sub) / GLOBAL)).backward()
            total += objective.item() * len(sub)
        output[kind] = total / len(indices)
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    return output


def load_cache():
    return torch.load(
        "long-relay-cache.pt", map_location="cpu", mmap=True, weights_only=True
    )


def initial(width):
    bridge = Relay("mlp", width).cuda()
    bridge.linear.load_state_dict(torch.load("long-relay-init.pt", weights_only=True))
    return bridge


def sweep(width, peak, updates):
    b = frozen_b()
    cache = load_cache()
    m = initial(width)
    pool = groups(cache, "train")
    opt = torch.optim.AdamW(m.parameters(), lr=peak, weight_decay=0.0)
    key = f"long-relay-w{width}-{peak:g}"
    best = float("inf")
    emit(
        "setup",
        width=width,
        peak=peak,
        updates=updates,
        batch=GLOBAL,
        warmup=WARMUP,
        params=sum(p.numel() for p in m.parameters()),
        weight_decay=0.0,
    )
    for i in range(updates):
        idx = batch_indices(pool, GLOBAL, 5071 + i)
        rate = peak * cosine(i, updates, WARMUP)
        loss = step_update(b, m, opt, [("real", cache, idx)], rate)
        if i % 4 == 0 or i == updates - 1:
            emit("train", step=i + 1, lr=rate, loss=loss)
        if i == 0 or (i + 1) % 8 == 0 or i == updates - 1:
            v = val(b, m, cache)
            mean = sum(v.values()) / len(v)
            emit("val", width=width, peak=peak, step=i + 1, mean=mean, by_source=v)
            if mean < best:
                best = mean
                atomic_save(m.state_dict(), key + ".pt")
    atomic_save(m.state_dict(), key + "-last.pt")
    emit("done", width=width, peak=peak, updates=updates)


def observed(path):
    text = path.read_text()
    if not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
    return [
        json.loads(line[7:]) for line in text.splitlines() if line.startswith("RESULT ")
    ]


def choose_snapshot():
    for _ in range(480):
        options = []
        for w in WIDTHS:
            for p in LRS:
                f = Path(f"long-relay-w{w}-{p:g}.log")
                if not f.exists():
                    continue
                es = observed(f)
                if any(e["stage"] == "done" for e in es):
                    options.append(
                        min(
                            (e for e in es if e["stage"] == "val"),
                            key=lambda e: e["mean"],
                        )
                    )
        if len(options) == len(WIDTHS) * len(LRS):
            return min(options, key=lambda r: r["mean"]), options
        time.sleep(5)
    raise TimeoutError("width/lr sweep not complete")


@torch.inference_mode()
def collect(a, b, m, step):
    allrows = raw("train")
    # Keep the prompt set stable so a refresh changes policy, not source mix.
    seed = random.Random(8938)
    candidates = [
        r
        for s in SOURCES
        for r in seed.sample([r for r in allrows if r["source"] == s], 32)
    ]
    hs, ts, ps, meta = [], [], [], []
    branches = []
    for i in range(0, len(candidates), 12):
        batch = candidates[i : i + 12]
        prefix = torch.tensor([r["ids"][:192] for r in batch], device="cuda")
        out = exp.rollout(a, b, m, prefix, 3, 3, 64)
        ids = torch.cat((prefix, out), dim=1)
        teacher_h = b.model(ids, use_cache=False).last_hidden_state
        top = torch.cat(
            [
                b.lm_head(teacher_h[:, j : j + 16]).argmax(-1)
                for j in range(191, 255, 16)
            ],
            dim=1,
        )
        keep = []
        picks = []
        for j, r in enumerate(batch):
            bad = (top[j] != out[j]).nonzero().flatten()
            if len(bad):
                start = int(bad[0])
                keep.append(j)
                picks.append(
                    torch.linspace(191 + start, 254, TAIL, device="cuda").round().long()
                )
                meta.append((r["source"], "replay", r["id"]))
                branches.append(start + 1)
        if keep:
            pos = torch.stack(picks)
            selected = teacher_h[torch.tensor(keep, device="cuda")[:, None], pos]
            ts.append(b.lm_head(selected).to(torch.bfloat16).cpu())
            hs.append(exp.lower(a, ids[keep], 3).cpu())
            ps.append(pos.cpu())
    scores = {s: sum(x[0] == s for x in meta) for s in SOURCES}
    if any(scores[s] < 96 // len(CYCLE) * CYCLE.count(s) for s in SOURCES):
        raise RuntimeError(f"Insufficient divergent replay examples: {scores}")
    fingerprint = hashlib.sha256(
        torch.cat(ts)[:, 0].contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()[:16]
    emit(
        "refresh",
        at_update=step,
        per_source=scores,
        mean_fork=sum(branches) / len(branches),
        fingerprint=fingerprint,
    )
    return dict(h=torch.cat(hs), target=torch.cat(ts), pos=torch.cat(ps), meta=meta)


def branches(mode):
    selected, _ = choose_snapshot()
    width, peak = selected["width"], selected["peak"]
    a, b, _ = exp.load_models()
    cache = load_cache()
    m = initial(width)
    m.load_state_dict(torch.load(f"long-relay-w{width}-{peak:g}.pt", weights_only=True))
    pool = groups(cache, "train")
    rate = peak * 0.5
    opt = torch.optim.AdamW(m.parameters(), lr=rate, weight_decay=0.0)
    emit(
        "branch_setup",
        mode=mode,
        source=selected,
        updates=REPLAY_STEPS,
        batch=GLOBAL,
        warmup=4,
        peak=rate,
        weight_decay=0.0,
    )
    replay = None
    for i in range(REPLAY_STEPS):
        if mode != "teacher" and (i == 0 or (mode == "refresh" and i % REFRESH == 0)):
            replay = None
            replay = collect(a, b, m.eval(), i)
        if replay is None:
            items = [("real", cache, batch_indices(pool, GLOBAL, 8127 + i))]
        else:
            items = [
                ("real", cache, batch_indices(pool, GLOBAL // 2, 8127 + i)),
                (
                    "replay",
                    replay,
                    batch_indices(groups(replay, "replay"), GLOBAL // 2, 971 + i),
                ),
            ]
        loss = step_update(b, m, opt, items, rate * cosine(i, REPLAY_STEPS, 4))
        if i % 4 == 0 or i == REPLAY_STEPS - 1:
            emit("branch_train", mode=mode, step=i + 1, loss=loss)
        if (i + 1) % 8 == 0:
            v = val(b, m, cache)
            emit(
                "branch_val",
                mode=mode,
                step=i + 1,
                mean=sum(v.values()) / len(v),
                by_source=v,
            )
    atomic_save(m.state_dict(), f"long-relay-branch-{mode}.pt")
    emit("branch_done", mode=mode)


@torch.inference_mode()
def evaluate(mode):
    selected, grid = choose_snapshot()
    if mode.startswith("width"):
        requested = int(mode[5:])
        selected = min(
            (r for r in grid if r["width"] == requested), key=lambda r: r["mean"]
        )
    a, b, tok = exp.load_models()
    width, peak = selected["width"], selected["peak"]
    m = initial(width).eval()
    path = (
        f"long-relay-w{width}-{peak:g}.pt"
        if mode in ("parent", "width768", "width3072")
        else f"long-relay-branch-{mode}.pt"
    )
    for _ in range(400):
        if Path(path).exists():
            break
        time.sleep(4)
    else:
        raise TimeoutError(path)
    m.load_state_dict(torch.load(path, weights_only=True))
    emit("selected", mode=mode, winner=selected, candidates=grid)
    test = raw("test")
    shared = None
    if mode in ("teacher", "fixed", "refresh"):
        reference = Path("long-eval-parent.log")
        for _ in range(240):
            if reference.exists():
                records = observed(reference)
                shared = {r["index"]: r for r in records if r["stage"] == "eval"}
                if len(shared) == len(test):
                    break
            time.sleep(4)
        else:
            raise TimeoutError("Parent native reference not complete")
        assert all(
            (shared[i]["source"], shared[i]["article_id"]) == (r["source"], r["id"])
            for i, r in enumerate(test)
        )
    for i in range(0, len(test), 10):
        batch = test[i : i + 10]
        prompt = torch.tensor([r["ids"] for r in batch], device="cuda")
        teacher = b(prompt, use_cache=False, logits_to_keep=TAIL).logits.float()
        student = exp.split_logits(b, m(exp.lower(a, prompt, 3)), 3, TAIL)
        proposed = exp.rollout(a, b, m, prompt, 3, 3, 256)
        if shared is None:
            native = b.generate(
                prompt,
                attention_mask=torch.ones_like(prompt),
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                eos_token_id=None,
            )[:, prompt.shape[1] :].tolist()
        else:
            native = [shared[i + j]["native"] for j in range(len(batch))]
        for j, r in enumerate(batch):
            emit(
                "eval",
                name=mode,
                index=i + j,
                source=r["source"],
                article_id=r["id"],
                candidate=proposed[j].tolist(),
                native=native[j],
                kl=exp.kl(student[j : j + 1], teacher[j : j + 1]).item(),
                agree=(student[j].argmax(-1) == teacher[j].argmax(-1))
                .float()
                .mean()
                .item(),
                text=tok.decode(proposed[j]),
                native_text=tok.decode(native[j]),
                prompt_tail=tok.decode(prompt[j, -48:]),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("cache", "sweep", "branch", "eval"))
    p.add_argument("--width", type=int, choices=WIDTHS, default=768)
    p.add_argument("--lr", type=float, choices=LRS, default=3e-4)
    p.add_argument(
        "--mode",
        choices=("teacher", "fixed", "refresh", "parent", "width768", "width3072"),
        default="teacher",
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(504)
    if args.action == "cache":
        cache_stage()
    elif args.action == "sweep":
        sweep(args.width, args.lr, UPDATES)
    elif args.action == "branch":
        branches(args.mode)
    else:
        evaluate(args.mode)


if __name__ == "__main__":
    main()
