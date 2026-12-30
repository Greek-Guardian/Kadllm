"""Distill native B on post-divergence relay histories and trace both paths."""

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, DynamicCache

import base_kl as exp
from diverse_relay import GLOBAL, SOURCES, TAIL, Relay, batch_indices, schedule
from diverse_relay_cases import CASES

ARCH = "mlp"
PEAK = 1e-4
STEPS = 16


def rows(split):
    return [
        r
        for l in Path("diverse-relay-data.jsonl").read_text().splitlines()
        if (r := json.loads(l))["split"] == split
    ]


def bridge_model(kind, path=None):
    m = Relay(kind).cuda()
    path = path or f"diverse-{kind}-0.0003.pt"
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m


def selected_logits(b, h, pos):
    return exp.logits(b, h[torch.arange(h.shape[0], device=h.device)[:, None], pos])


@torch.inference_mode()
def generate_cache():
    a, b, tok = exp.load_models()
    bridge = bridge_model(ARCH).eval()
    train = rows("train")
    rng = random.Random(10010)
    train = [
        r
        for s in SOURCES
        for r in rng.sample([r for r in train if r["source"] == s], 40)
    ]
    hs, targets, positions, metadata = [], [], [], []
    for i in range(0, len(train), 8):
        group = train[i : i + 8]
        prefix = torch.tensor([r["ids"][:128] for r in group], device="cuda")
        continuation = exp.rollout(a, b, bridge.streaming(), prefix, 3, 3, 128)
        ids = torch.cat((prefix, continuation), dim=1)
        h_teacher = b.model(ids, use_cache=False).last_hidden_state
        teacher_top = []
        for j in range(127, 255, 16):
            teacher_top.append(b.lm_head(h_teacher[:, j : j + 16]).argmax(-1))
        teacher_top = torch.cat(teacher_top, dim=1)
        picks = []
        keep = []
        for j, r in enumerate(group):
            mismatch = (teacher_top[j] != continuation[j]).nonzero().flatten()
            if not len(mismatch):
                continue
            branch = int(mismatch[0])
            keep.append(j)
            picks.append(
                torch.linspace(127 + branch, 254, TAIL, device="cuda").round().long()
            )
            metadata.append((r["source"], r["id"], branch + 1))
        if keep:
            pos = torch.stack(picks)
            hs.append(exp.lower(a, ids[keep], 3).cpu())
            selected = h_teacher[torch.tensor(keep, device="cuda")[:, None], pos]
            targets.append(b.lm_head(selected).to(torch.bfloat16).cpu())
            positions.append(pos.cpu())
        if i % 32 == 0:
            exp.emit("replay_progress", visited=i + len(group), retained=len(metadata))
    cache = dict(
        h=torch.cat(hs),
        target=torch.cat(targets),
        pos=torch.cat(positions),
        meta=metadata,
    )
    assert all(sum(s == r[0] for r in metadata) >= 16 for s in SOURCES)
    torch.save(cache, "diverse-replay-cache-v2.tmp")
    Path("diverse-replay-cache-v2.tmp").replace("diverse-replay-cache-v2.pt")
    exp.emit(
        "replay_cache",
        per_source={s: sum(r[0] == s for r in metadata) for s in SOURCES},
        mean_branch=sum(r[2] for r in metadata) / len(metadata),
    )


def loss(b, m, cache, indices, generated):
    h = cache["h"][indices].cuda()
    target = cache["target"][indices].cuda().float()
    if generated:
        state, _ = exp.blocks(b, m(h), 4, len(b.model.layers))
        logits = selected_logits(b, state, cache["pos"][indices].cuda())
    else:
        logits = exp.split_logits(b, m(h), 3, TAIL)
    return exp.kl(logits, target)


@torch.no_grad()
def validation(b, m, cache):
    result = {}
    for s in SOURCES:
        idx = [
            i
            for i, (source, split, _) in enumerate(cache["meta"])
            if source == s and split == "val"
        ]
        result[s] = sum(
            loss(b, m, cache, idx[j : j + 8], False).item() * len(idx[j : j + 8])
            for j in range(0, len(idx), 8)
        ) / len(idx)
    return result


def tune(mode):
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
    replay = (
        torch.load(
            "diverse-replay-cache-v2.pt",
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        if mode == "mixed"
        else None
    )
    train = {
        s: [
            i
            for i, (source, split, _) in enumerate(cache["meta"])
            if source == s and split == "train"
        ]
        for s in SOURCES
    }
    rp = (
        {s: [i for i, r in enumerate(replay["meta"]) if r[0] == s] for s in SOURCES}
        if replay is not None
        else {}
    )
    bridge = bridge_model(ARCH)
    opt = torch.optim.AdamW(bridge.parameters(), lr=PEAK, weight_decay=0.0)
    exp.emit(
        "replay_setup",
        mode=mode,
        batch=GLOBAL,
        peak=PEAK,
        steps=STEPS,
        weight_decay=0.0,
        initial=validation(b, bridge, cache),
    )
    for step in range(STEPS):
        real = batch_indices(train, 14117 + step)
        if replay is not None:
            real = real[: GLOBAL // 2]
            rng = random.Random(541 + step)
            by_s = {s: rng.sample(rp[s], 16) for s in SOURCES}
            fake = [i for row in zip(*(by_s[s] for s in SOURCES)) for i in row]
        else:
            fake = []
        opt.zero_grad(set_to_none=True)
        lr = PEAK * schedule(step, STEPS)
        opt.param_groups[0]["lr"] = lr
        totals = {}
        for idx, data, generated in ((real, cache, False), (fake, replay, True)):
            total = 0.0
            for j in range(0, len(idx), 8):
                batch = idx[j : j + 8]
                value = loss(b, bridge, data, batch, generated) * len(batch) / GLOBAL
                value.backward()
                total += value.item()
            if idx:
                totals["generated" if generated else "real"] = total * GLOBAL / len(idx)
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        exp.emit("replay_train", mode=mode, step=step + 1, lr=lr, loss=totals)
        if (step + 1) % 4 == 0:
            scores = validation(b, bridge, cache)
            exp.emit(
                "replay_val",
                mode=mode,
                step=step + 1,
                by_source=scores,
                mean=sum(scores.values()) / len(scores),
            )
    name = f"diverse-replay-{mode}" + ("-v2" if mode == "mixed" else "")
    torch.save(bridge.state_dict(), f"{name}.tmp")
    Path(f"{name}.tmp").replace(f"{name}.pt")


@torch.no_grad()
def forced_trace(a, b, m, prefix, trajectory, tokenizer):
    # Step t distribution is computed after consuming tokens [0, t).
    seq = torch.cat((prefix, trajectory[:, :-1]), dim=1)
    h = exp.lower(a, seq, 3)
    student, _ = exp.blocks(b, m(h), 4, len(b.model.layers))
    teacher = b.model(seq, use_cache=False).last_hidden_state
    start = prefix.shape[1] - 1
    records = []
    for j in range(0, trajectory.shape[1], 16):
        sl = slice(start + j, start + j + 16)
        q = exp.logits(b, student[:, sl]).log_softmax(-1)
        p = b.lm_head(teacher[:, sl]).float().log_softmax(-1)
        kl = (p.exp() * (p - q)).sum(-1)[0]
        st, bt = q.argmax(-1)[0], p.argmax(-1)[0]
        lp = q.gather(-1, bt[None, :, None])[0, :, 0]
        for k, (s, t, d, l) in enumerate(
            zip(st.tolist(), bt.tolist(), kl.tolist(), lp.tolist())
        ):
            adv = trajectory[0, j + k].item()
            records.append(
                dict(
                    step=j + k + 1,
                    relay_top=s,
                    b_top=t,
                    forced=adv,
                    kl=d,
                    b_choice_p_relay=float(torch.exp(torch.tensor(l))),
                    relay_text=tokenizer.decode([s]),
                    b_text=tokenizer.decode([t]),
                    forced_text=tokenizer.decode([adv]),
                )
            )
    return records


@torch.inference_mode()
def evaluate(phase):
    a, b, tok = exp.load_models()
    test = rows("test")
    if phase == "before":
        methods = [(k, None) for k in ("linear", "mlp", "transformer")]
    else:
        methods = [("mlp", "more"), ("mlp", "mixed")]
    for i in CASES:
        r = test[i]
        prefix = torch.tensor([r["ids"][:256]], device="cuda")
        native = b.generate(
            prefix,
            attention_mask=torch.ones_like(prefix),
            do_sample=False,
            max_new_tokens=256,
            eos_token_id=None,
            pad_token_id=tok.eos_token_id,
        )[:, 256:]
        for kind, mode in methods:
            bridge = bridge_model(
                kind,
                None
                if mode is None
                else (
                    "diverse-replay-mixed-v2.pt"
                    if mode == "mixed"
                    else "diverse-replay-more.pt"
                ),
            ).eval()
            auto = exp.rollout(a, b, bridge.streaming(), prefix, 3, 3, 256)
            paths = {}
            for label, history in (("B_history", native), ("relay_history", auto)):
                trace = forced_trace(a, b, bridge, prefix, history, tok)
                paths[label] = trace
            exp.emit(
                "replay_eval",
                case=i,
                source=r["source"],
                name=mode or kind,
                candidate=auto[0].tolist(),
                native=native[0].tolist(),
                text=tok.decode(auto[0]),
                native_text=tok.decode(native[0]),
                original=tok.decode(r["ids"][256:512]),
                prompt_tail=tok.decode(prefix[0, -48:]),
                paths=paths,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("cache", "more", "mixed", "before", "after"))
    mode = p.parse_args().mode
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(405)
    if mode == "cache":
        generate_cache()
    elif mode in ("more", "mixed"):
        tune(mode)
    else:
        evaluate(mode)
