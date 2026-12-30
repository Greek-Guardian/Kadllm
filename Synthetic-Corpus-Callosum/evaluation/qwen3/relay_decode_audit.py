"""Paired forced-token audit and independent greedy benchmarks for SCC."""

import argparse
import json
from pathlib import Path
import time

import torch
from transformers.cache_utils import DynamicCache

import base_kl as exp
from diverse_relay import Relay
from long_relay import raw
from relay_graph import ExactGraphDecoder, RelayDecoder


MODES = (
    "static_narrow",
    "static_mask",
    "flash_dynamic",
    "flash_static",
    "flash_poison",
    "flash_graph",
)


def load():
    a, b, tok = exp.load_models()
    state = torch.load(
        Path("heavy-relay-linear-10000/best.pt"), map_location="cpu", weights_only=True
    )
    bridge = Relay("linear").cuda().eval()
    bridge.load_state_dict(state["bridge"])
    exp.emit("audit_checkpoint", step=state["step"])
    return a, b, bridge, tok


def oracle(a, b, bridge, prompt, steps):
    ca, cb = [DynamicCache(config=m.config) for m in (a, b)]
    h = bridge(exp.lower(a, prompt, 3, cache=ca))
    h, _ = exp.blocks(b, h, 4, len(b.model.layers), cache=cb)
    for j in range(steps):
        z = exp.logits(b, h[:, -1:])
        token = z.argmax(-1)
        yield z, token, (ca, cb)
        p = prompt.shape[1] + j
        h = bridge(exp.lower(a, token, 3, p, ca))
        h, _ = exp.blocks(b, h, 4, len(b.model.layers), p, cb)


def kv_delta(caches, ref, length):
    if not all(
        cache.get_seq_length(i) == length
        for cache, ix in zip(caches, (range(4), range(4, 36)))
        for i in ix
    ):
        raise AssertionError("KV length mismatch")
    return torch.stack(
        [
            (value[:, :, :length].float() - expected.float()).abs().amax()
            for left, right, ix in zip(caches, ref, (range(4), range(4, 36)))
            for i in ix
            for value, expected in (
                (left.layers[i].keys, right.layers[i].keys),
                (left.layers[i].values, right.layers[i].values),
            )
        ]
    ).view(-1, 2)


def first_attention(a, b, decoder, ids):
    from flash_attn import flash_attn_with_kvcache
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    cached = [DynamicCache(config=m.config) for m in (a, b)]
    z = decoder(ids, torch.arange(ids.shape[1], device=ids.device)[None, :], *cached)
    token = z.argmax(-1)
    layer = decoder.lower[0]
    attn = layer.self_attn
    h = layer.input_layernorm(decoder.embedding(token))
    dims = (*h.shape[:2], -1, attn.head_dim)
    q = attn.q_norm(attn.q_proj(h).view(dims)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(h).view(dims)).transpose(1, 2)
    v = attn.v_proj(h).view(dims).transpose(1, 2)
    pos = torch.tensor([[ids.shape[1]]], device=ids.device)
    q, k = apply_rotary_pos_emb(q, k, *decoder.rotary_a(h, pos))
    q, k, v = q.contiguous(), *cached[0].update(k, v, 0)
    scale = attn.scaling
    groups = q.shape[1] // k.shape[1]
    k_exp = k.repeat_interleave(groups, dim=1)
    v_exp = v.repeat_interleave(groups, dim=1)
    z = (q.float() @ k_exp.float().transpose(-1, -2) * scale).softmax(
        -1
    ) @ v_exp.float()
    sdpa = torch.nn.functional.scaled_dot_product_attention(
        q, k_exp, v_exp, scale=scale
    )
    fa = flash_attn_with_kvcache(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        cache_seqlens=torch.full(
            (ids.shape[0],), k.shape[2], dtype=torch.int32, device=ids.device
        ),
        softmax_scale=scale,
    ).transpose(1, 2)
    exp.emit(
        "first_attention",
        position=pos.item(),
        kv_length=k.shape[2],
        sdpa_fa=(sdpa.float() - fa.float()).abs().max().item(),
        sdpa_fp32=(sdpa.float() - z).abs().max().item(),
        fa_fp32=(fa.float() - z).abs().max().item(),
        sdpa_fa_rmse=(sdpa.float() - fa.float()).square().mean().sqrt().item(),
    )


def track(a, b, bridge, decoder, ids):
    first_attention(a, b, decoder, ids)
    sessions = {mode: decoder.session(ids, 256, mode) for mode in MODES}
    first = {
        mode: {"logits": None, "top1": None, "max": 0.0, "mismatches": 0}
        for mode in MODES
    }
    prev = None
    for j, (ref, token, caches) in enumerate(oracle(a, b, bridge, ids, 256)):
        zs = {
            mode: (s.first if j == 0 else s.advance(prev)).float()
            for mode, s in sessions.items()
        }
        for mode, z in zs.items():
            delta = (ref - z).abs()
            maxdiff = delta.amax().item()
            top = z.argmax(-1)
            wrong = (top != token).flatten()
            state = first[mode]
            state["max"] = max(state["max"], maxdiff)
            state["mismatches"] += int(wrong.sum())
            if maxdiff and state["logits"] is None:
                state["logits"] = [j, maxdiff]
            if wrong.any() and state["top1"] is None:
                k = int(wrong.nonzero()[0])
                old, new = int(token[k]), int(top[k])
                state["top1"] = {
                    "step": j,
                    "row": k,
                    "old": old,
                    "new": new,
                    "old_logits": ref[k, 0, [old, new]].tolist(),
                    "new_logits": z[k, 0, [old, new]].tolist(),
                }
        for left, right in (
            ("flash_static", "flash_graph"),
            ("flash_static", "flash_poison"),
        ):
            assert torch.equal(zs[left], zs[right]), (left, right, j)
        if j in (0, 1, 2, 16, 64, 128, 255):
            for mode in (
                "static_narrow",
                "static_mask",
                "flash_dynamic",
                "flash_static",
                "flash_graph",
            ):
                s = sessions[mode]
                length = ids.shape[1] + j
                assert s.end == int(s.position.item()) == length
                kv = kv_delta(s.caches, caches, length)
                exp.emit(
                    "audit_kv",
                    mode=mode,
                    step=j,
                    first_layer=kv[0].tolist(),
                    max_by_stage=[kv[:4].amax().item(), kv[4:].amax().item()],
                )
        prev = token
    exp.emit(
        "audit_summary",
        examples=len(ids),
        steps=256,
        variants=first,
        graph_matches_eager_flash=True,
        poison_matches_flash=True,
    )


def repeated(tokens, n):
    t = tokens[:n]
    grams = list(zip(t, t[1:], t[2:], t[3:]))
    return 1 - len(set(grams)) / len(grams)


def greedy(a, b, bridge, decoder, mode, shard, shards):
    rows = raw("test")
    logs = [
        json.loads(l[7:])
        for l in open("heavy-relay-linear-eval.log")
        if l.startswith("RESULT ")
    ]
    expected = {x["index"]: x["candidate"] for x in logs if x["stage"] == "eval"}
    captured = None
    for start in range(10 * shard, len(rows), 10 * shards):
        ids = torch.tensor([r["ids"] for r in rows[start : start + 10]], device="cuda")
        if mode == "exact_graph" and captured is None:
            torch.cuda.synchronize()
            start_capture = time.perf_counter()
            captured = ExactGraphDecoder(decoder, ids, 256)
            torch.cuda.synchronize()
            exp.emit(
                "graph_capture",
                seconds=time.perf_counter() - start_capture,
                peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
        for steps in (128, 256):
            results = {}
            for variant in ("reference", mode):
                torch.cuda.synchronize()
                t = time.perf_counter()
                if variant == "reference":
                    out = exp.rollout(a, b, bridge, ids, 3, 3, steps)
                elif captured is not None:
                    out = captured.generate(ids, steps)
                else:
                    out = decoder.generate(ids, steps, variant)
                torch.cuda.synchronize()
                results[variant] = (time.perf_counter() - t, out.tolist())
            ref = results["reference"][1]
            assert ref == [expected[i][:steps] for i in range(start, start + len(ids))]
            for variant in results:
                seconds, outputs = results[variant]
                exp.emit(
                    "greedy_audit",
                    variant=variant,
                    start=start,
                    steps=steps,
                    seconds=seconds,
                    equal=[x == y for x, y in zip(outputs, ref)],
                    repeat=[repeated(x, steps) for x in outputs],
                )


@torch.inference_mode()
def main(args):
    torch.set_num_threads(2)
    a, b, bridge, _ = load()
    decoder = RelayDecoder(a, b, bridge).eval()
    if args.task == "trace":
        ids = torch.tensor([r["ids"] for r in raw("test")[:10]], device="cuda")
        track(a, b, bridge, decoder, ids)
    else:
        greedy(a, b, bridge, decoder, args.mode, args.shard, args.shards)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["trace", "greedy"])
    p.add_argument("--mode", default="flash_graph")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    main(p.parse_args())
