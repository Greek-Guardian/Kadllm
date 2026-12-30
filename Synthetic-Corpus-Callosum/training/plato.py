"""Functional key transfer; run from a directory containing facts.json and checkpoints."""

from contextlib import ExitStack
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import json
import random
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PATHS = {"gpt": "gpt2", "base": "../qwen_scope_followup/base", "chat": "../j_space_1p7"}
GRID = {"gpt": [3, 8, 13, 18], "base": [2, 6, 10, 14], "chat": [2, 6, 10, 14]}
PATHS["nine"] = "../../.model/Qwen3.5-9B"
GRID["nine"] = [3, 7, 11, 15]
facts = None


def data(name):
    tok = AutoTokenizer.from_pretrained(PATHS[name])
    rows = []
    for f in facts:
        pre, post = f["template"].split("{}")
        subject_end = len(pre + f["subject"])
        prompt = pre + f["subject"] + post
        enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=False)
        positions = [
            i
            for i, (a, b) in enumerate(enc.offset_mapping)
            if a < subject_end and b > len(pre)
        ]
        i = positions[-1]
        assert (
            i > 0
            and i < len(enc.input_ids) - 1
            and enc.offset_mapping[i][1] == subject_end
        )
        full = tok.encode(prompt + " " + f["answer"], add_special_tokens=False)
        exact = len(full) == len(enc.input_ids) + 1 and full[:-1] == enc.input_ids
        rows.append((enc.input_ids, i, full[-1] if exact else -1))
    return rows


def load(name):
    if name == "nine":
        from transformers import Qwen3_5ForConditionalGeneration

        m = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                PATHS[name], dtype=torch.bfloat16, attn_implementation="eager"
            )
            .cuda()
            .eval()
        )
        return m, m.model.language_model.layers
    model = (
        AutoModelForCausalLM.from_pretrained(
            PATHS[name], dtype=torch.bfloat16, attn_implementation="eager"
        )
        .cuda()
        .eval()
    )
    return model, model.transformer.h if name == "gpt" else model.model.layers


def batch(rows, idx):
    seq = [rows[i][0] for i in idx]
    lengths = torch.tensor(list(map(len, seq)), device="cuda")
    ids = torch.zeros(len(idx), int(lengths.max()), device="cuda", dtype=torch.long)
    for j, s in enumerate(seq):
        ids[j, : len(s)] = torch.tensor(s, device="cuda")
    return (
        ids,
        torch.arange(ids.shape[1], device="cuda")[None, :] < lengths[:, None],
        lengths - 1,
        torch.tensor([rows[i][1] for i in idx], device="cuda"),
    )


def extract(name):
    rows = data(name)
    model, blocks = load(name)
    layers = GRID[name]
    n = len(rows)
    keys = {
        layer: torch.zeros(
            n, model.config.get_text_config().hidden_size, dtype=torch.bfloat16
        )
        for layer in layers
    }
    preds = np.full(n, -1)
    ranked = np.zeros(n, dtype=bool)
    candidates = defaultdict(Counter)
    for f, (_, _, answer) in zip(facts, rows):
        if answer >= 0 and f["split"] == "train":
            candidates[f["rel"]][answer] += 1
    eligible = sorted(
        [i for i, r in enumerate(rows) if r[2] >= 0], key=lambda i: len(rows[i][0])
    )
    for start in range(0, len(eligible), 48):
        idx = eligible[start : start + 48]
        x, mask, end, pos = batch(rows, idx)
        b = torch.arange(len(idx), device="cuda")
        with ExitStack() as stack:
            for layer in layers:

                def capture(m, args, out, layer=layer):
                    h = out[0] if isinstance(out, tuple) else out
                    keys[layer][idx] = h[b, pos].cpu()

                stack.enter_context(blocks[layer].register_forward_hook(capture))
            logits = (
                model(x, attention_mask=mask, use_cache=False).logits[b, end].float()
            )
        preds[idx] = logits.argmax(-1).cpu().numpy()
        for j, i in enumerate(idx):
            ans = rows[i][2]
            # Distractors never include the correct answer twice.
            cand = [ans] + [
                v for v, _ in candidates[facts[i]["rel"]].most_common() if v != ans
            ][:49]
            ranked[i] = (
                bool(logits[j, ans] > logits[j, cand[1:]].max())
                if len(cand) > 1
                else False
            )
    torch.save(
        dict(
            keys=keys,
            preds=torch.tensor(preds),
            ranked=torch.tensor(ranked),
            answers=torch.tensor([r[2] for r in rows]),
        ),
        name + ".pt",
    )
    print(
        name,
        "eligible",
        len(eligible),
        "correct",
        sum(rows[i][2] == preds[i] for i in eligible),
        flush=True,
    )


def cache(name):
    return torch.load(name + ".pt", map_location="cpu", weights_only=True)


def fit(A, B, typ="rot"):
    # Rows are paired subjects, columns are hidden coordinates. FP64 controls null-space roundoff.
    A, B = A.double(), B.double()
    ma, mb = A.mean(0), B.mean(0)
    X, Y = A - ma, B - mb
    if typ == "mean":
        return lambda h: mb.float().expand(len(h), -1)
    if typ.startswith("pc"):
        k = int(typ[2:])
        k = min(k, len(A) - 1, A.shape[1], B.shape[1])
        va = torch.linalg.svd(X, full_matrices=False).Vh[:k].T
        vb = torch.linalg.svd(Y, full_matrices=False).Vh[:k].T
        X, Y = X @ va, Y @ vb
    cross = X.T @ Y
    if typ == "random":
        rot = torch.linalg.qr(
            torch.randn(
                max(cross.shape),
                min(cross.shape),
                dtype=torch.double,
                generator=torch.Generator().manual_seed(7801),
            )
        ).Q
        if rot.shape != cross.shape:
            rot = rot.T
    else:
        u, singular, vt = torch.linalg.svd(cross, full_matrices=False)
        if typ == "supported":
            keep = singular > singular[0] * 1e-10
            rot = u[:, keep] @ vt[keep]
        else:
            rot = u @ vt
    rot *= Y.norm() / X.norm()
    if typ.startswith("pc"):
        rot = va @ rot @ vb.T
    R = rot.float()
    return lambda h: (h.float() - ma.float()) @ R + mb.float()


def pairs(indices, seed):
    rng = random.Random(seed)
    by = defaultdict(list)
    for i in indices:
        by[facts[i]["rel"]].append(i)
    out = []
    for group in by.values():
        for i in group:
            others = [
                j
                for j in group
                if facts[i]["answer"] != facts[j]["answer"]
                and facts[i]["subject"].casefold() != facts[j]["subject"].casefold()
            ]
            if others:
                out.append((i, rng.choice(others)))
    return out


class Recipient:
    def __init__(self, name):
        self.rows = data(name)
        self.model, self.blocks = load(name)

    def swap(self, ps, states, layer):
        pred = []
        for a in range(0, len(ps), 48):
            ij = ps[a : a + 48]
            idx = [t for _, t in ij]
            x, mask, end, pos = batch(self.rows, idx)
            b = torch.arange(len(idx), device="cuda")

            def patch(module, args, out):
                h = out[0] if isinstance(out, tuple) else out
                y = h.clone()
                y[b, pos] = states[a : a + len(ij)].to(h)
                return (y, *out[1:]) if isinstance(out, tuple) else y

            with self.blocks[layer].register_forward_hook(patch):
                logits = self.model(x, attention_mask=mask, use_cache=False).logits[
                    b, end
                ]
            pred.extend(logits.argmax(-1).tolist())
        return np.array(pred, dtype=int)


def experiment(src, dst, bridge):
    A, B = cache(src), cache(dst)
    recipient = Recipient(dst)

    def ok(c):
        return ((c["answers"] >= 0) & (c["answers"] == c["preds"])).numpy()

    known = ok(A) & ok(B)
    splits = np.array([f["split"] for f in facts])

    def ix(split):
        return np.flatnonzero(known & (splits == split)).tolist()

    tr = ix("train")
    va = pairs(ix("val"), 919)
    te = pairs(ix("test"), 920)
    truth = B["answers"].numpy()

    def hit(ps, states, layer):
        return recipient.swap(ps, states, layer) == truth[[i for i, _ in ps]]

    scores = {}
    for la in GRID[src]:
        for lb in GRID[dst]:
            M = fit(A["keys"][la][tr], B["keys"][lb][tr])
            scores[la, lb] = float(
                hit(va, M(A["keys"][la][[i for i, _ in va]]), lb).mean()
            )
    la, lb = max(scores, key=scores.get)
    X, Y = A["keys"][la], B["keys"][lb]
    m = fit(X[tr], Y[tr])
    i = [i for i, _ in te]
    j = [j for _, j in te]
    rr = np.random.default_rng(433)
    perm = rr.permutation(tr).tolist()
    relperm = tr.copy()
    for rel in sorted(set(f["rel"] for f in facts)):
        pos = [k for k, t in enumerate(tr) if facts[t]["rel"] == rel]
        for k, t in zip(pos, rr.permutation([tr[k] for k in pos])):
            relperm[k] = t
    methods = {
        "rotation": m,
        "supported": fit(X[tr], Y[tr], "supported"),
        "shuffled": fit(X[tr], Y[perm]),
        "random": fit(X[tr], Y[tr], "random"),
        "within_relation_shuffle": fit(X[tr], Y[relperm]),
        "mean": fit(X[tr], Y[tr], "mean"),
    }
    for k in [16, 64, 256]:
        methods["pc" + str(k)] = fit(X[tr], Y[tr], "pc" + str(k))
    flags = {k: hit(te, fn(X[i]), lb) for k, fn in methods.items()}
    flags["self"] = hit(te, Y[i], lb)
    identity = recipient.swap(te, Y[j], lb)
    identity_agreement = int((identity == B["preds"].numpy()[j]).sum())
    flags["unchanged"] = B["preds"].numpy()[j] == truth[i]
    results = {
        "src": src,
        "dst": dst,
        "known": {s: len(ix(s)) for s in ["train", "val", "test"]},
        "n_val": len(va),
        "n_test": len(te),
        "identity_agreement": identity_agreement,
        "grid": {str(k): v for k, v in scores.items()},
        "layers": [la, lb],
        "test": {k: int(f.sum()) for k, f in flags.items()},
        "test_pairs": te,
        "test_hits": {k: v.tolist() for k, v in flags.items()},
    }
    results["repeat_pairing"] = {}
    for seed in range(921, 929):
        ps = pairs(ix("test"), seed)
        donor = [a for a, _ in ps]
        results["repeat_pairing"][seed] = {
            k: int(hit(ps, methods[k](X[donor]), lb).sum())
            for k in ["rotation", "within_relation_shuffle"]
        }
    results["by_relation"] = {}
    for rel in sorted(set(facts[a]["rel"] for a in i)):
        idx = [n for n, t in enumerate(i) if facts[t]["rel"] == rel]
        results["by_relation"][rel] = {
            "n": len(idx),
            **{
                k: int(flags[k][idx].sum())
                for k in ["rotation", "self", "within_relation_shuffle"]
            },
        }
    demo = [(len(facts) - 2, len(facts) - 1)]
    pred = recipient.swap(demo, m(X[[demo[0][0]]]), lb)
    tok = AutoTokenizer.from_pretrained(PATHS[dst])
    results["demo"] = {
        k: tok.decode([int(v)])
        for k, v in {
            "france": B["preds"][-2],
            "germany": B["preds"][-1],
            "swap": pred[0],
            "self_swap": recipient.swap(demo, Y[[-2]], lb)[0],
        }.items()
    }
    misses = np.flatnonzero((splits == "test") & ok(A) & (~ok(B)) & (truth >= 0))
    dark = [int(t) for t in misses if B["ranked"][t]]
    darkps = [(t, t) for t in dark]
    results["dark"] = {
        "misses": len(misses),
        "rank_evidence": len(dark),
        "eligible": dark,
        "recovered": {
            k: int(hit(darkps, methods[k](X[dark]), lb).sum())
            for k in ["rotation", "mean", "shuffled", "random"]
        }
        if dark
        else {},
    }
    if bridge:
        C = cache(bridge)
        t = [x for x in tr if ok(C)[x]]
        vp = pairs([x for x in ix("val") if ok(C)[x]], 102)
        tp = pairs([x for x in ix("test") if ok(C)[x]], 103)

        def srcrows(ps):
            return X[[a for a, _ in ps]]

        grid = {}
        maps = {}
        for layer in GRID[bridge]:
            to_mid = fit(X[t], C["keys"][layer][t])
            to_end = fit(C["keys"][layer][t], Y[t])
            maps[layer] = (to_mid, to_end)
            grid[layer] = float(hit(vp, to_end(to_mid(srcrows(vp))), lb).mean())
        layer = max(grid, key=grid.get)
        a, b = maps[layer]
        direct = hit(tp, fit(X[t], Y[t])(srcrows(tp)), lb)
        chained = hit(tp, b(a(srcrows(tp))), lb)
        results["chain"] = {
            "bridge": bridge,
            "layer": layer,
            "train": len(t),
            "val": len(vp),
            "test": len(tp),
            "direct": int(direct.sum()),
            "chain": int(chained.sum()),
            "grid": grid,
        }
    Path(f"{src}-{dst}.json").write_text(json.dumps(results))
    print(
        src,
        dst,
        results["layers"],
        len(te),
        results["test"],
        results["dark"]["recovered"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["extract", "evaluate"])
    p.add_argument("name")
    p.add_argument("--to")
    p.add_argument("--bridge")
    args = p.parse_args()
    facts = json.loads(Path("facts.json").read_text())
    torch.set_num_threads(6)
    with torch.inference_mode():
        if args.action == "extract":
            extract(args.name)
        else:
            experiment(args.name, args.to, args.bridge)
