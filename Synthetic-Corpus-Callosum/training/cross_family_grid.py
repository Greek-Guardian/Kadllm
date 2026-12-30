"""Paired Procrustes screening of nine cross-family layer cuts."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import json

import yaml
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

from base_kl import Bridge, kl
from cross_family_tokens import TokenRelay
from long_relay import raw

ASSETS = Path("cross-family-assets")
CFG = yaml.safe_load(Path(__file__).with_name("cross_family_relay.yaml").read_text())
QWEN, LLAMA = CFG["models"]
CUTS = CFG["cuts"]


def load(name):
    cls = AutoModelForImageTextToText if name == QWEN else AutoModelForCausalLM
    model = cls.from_pretrained(
        ASSETS / name,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": torch.cuda.current_device()},
    )
    model.eval().requires_grad_(False)
    stack = model.model.language_model if name == QWEN else model.model
    return stack, model.lm_head, AutoTokenizer.from_pretrained(ASSETS / name)


@contextmanager
def layers(stack, start, end, normalize=True):
    original, norm = stack.layers, stack.norm
    kinds = getattr(stack.config, "layer_types", None)
    try:
        stack.layers = original[start:end]
        if kinds is not None:
            stack.config.layer_types = kinds[start:end]
        if not normalize:
            stack.norm = torch.nn.Identity()
        yield stack
    finally:
        stack.layers, stack.norm = original, norm
        if kinds is not None:
            stack.config.layer_types = kinds


def collect(stack, ids):
    states = {}

    def capture(i):
        def hook(module, args, out):
            states[i] = out

        return hook

    hooks = [stack.layers[i].register_forward_hook(capture(i)) for i in CUTS]
    try:
        with layers(stack, 0, max(CUTS) + 1, False):
            stack(input_ids=ids, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return states


def tensor(ids):
    return torch.tensor(ids, device="cuda").unsqueeze(0)


def stratified(rows, count):
    seen = defaultdict(int)
    for row in rows:
        if seen[row["source"]] < count:
            seen[row["source"]] += 1
            yield row


@torch.inference_mode()
def main(reverse, common_key=None):
    names = (LLAMA, QWEN) if reverse else (QWEN, LLAMA)
    if common_key:
        from common_endpoint_data import names as pair_names, ROOT
        from common_endpoints import Alignment

        names = pair_names(common_key)
    a, _, at = load(names[0])
    b, head, bt = load(names[1])
    rt = TokenRelay(at, bt)
    old = AutoTokenizer.from_pretrained("Qwen3-4B-Base")
    root = Path("cross-family-grid") / names[1]
    if common_key:
        alignment = Alignment(at, bt)
        assert alignment.identical, (
            "The common-grid fast path requires identical ordinary tokenization"
        )
        root = ROOT / common_key
    root.mkdir(parents=True, exist_ok=True)

    def inputs(row):
        text = old.decode(row["ids"], clean_up_tokenization_spaces=False)
        ids = bt.encode(text, add_special_tokens=False)[
            : CFG["grid"]["receiver_context_limit"]
        ]
        if common_key:
            native = at.encode(text, add_special_tokens=False)[: len(ids)]
            assert native == ids and all(i in alignment.abytes for i in ids)
            return tensor(ids), tensor(native), list(range(len(ids)))
        expanded, ends = rt.sequence(ids)
        return tensor(ids), tensor(expanded), ends

    x, y = defaultdict(list), defaultdict(list)
    for row in stratified(raw("train"), CFG["grid"]["fit_articles_per_source"]):
        ids, donor, ends = inputs(row)
        ax, by = collect(a, donor), collect(b, ids)
        for cut in CUTS:
            x[cut].append(ax[cut][0, ends[::2]].float())
            y[cut].append(by[cut][0, ::2].float())
    x = {i: torch.cat(v) for i, v in x.items()}
    y = {j: torch.cat(v) for j, v in y.items()}
    maps = {}
    for i, xv in x.items():
        for j, yv in y.items():
            xm, ym = xv.mean(0), yv.mean(0)
            xc, yc = xv - xm, yv - ym
            u, _, vt = torch.linalg.svd(yc.T @ xc, full_matrices=False, driver="gesvd")
            w = (yc.norm() / xc.norm()) * (u @ vt)
            m = Bridge(w.shape[1], w.shape[0]).cuda()
            m.linear.weight.copy_(w)
            m.linear.bias.copy_(ym - w @ xm)
            maps[i, j] = m
    scores = defaultdict(list)
    for row in stratified(raw("val"), CFG["grid"]["validation_articles_per_source"]):
        ids, donor, ends = inputs(row)
        target = head(b(ids, use_cache=False).last_hidden_state[:, -16:]).float()
        ax = collect(a, donor)
        for (i, j), m in maps.items():
            with layers(b, j + 1, None):
                hidden = b(
                    inputs_embeds=m(ax[i][:, ends]), use_cache=False
                ).last_hidden_state
            scores[i, j].append(kl(head(hidden[:, -16:]).float(), target).item())
    means = {k: sum(v) / len(v) for k, v in scores.items()}
    best = min(means, key=means.get)
    report = dict(
        models=names,
        cuts=best,
        fit_positions=len(x[CUTS[0]]),
        rows=len(scores[best]),
        kl={str(k): v for k, v in means.items()},
        paired={str(k): v for k, v in scores.items()},
    )
    (root / "grid.json").write_text(json.dumps(report, indent=2))
    torch.save(maps[best].state_dict(), root / "init.pt")
    print(names, best, means, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--common-key")
    args = parser.parse_args()
    main(args.reverse, args.common_key)
