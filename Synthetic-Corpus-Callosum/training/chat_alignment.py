"""Fit on aligned chat tokens and select layers by held-out swaps."""

import json
import random

import torch
from transformers import AutoTokenizer

import context_transfer as ct
from plato import PATHS, load

A_LAYERS = (3, 7, 11, 15)
B_LAYERS = (2, 6, 10, 14)


def examples():
    rng = random.Random(624)
    words = "apple lemon peach plum mango melon grape pear red blue green white black orange yellow purple gold silver pink brown gray cyan violet indigo".split()
    rng.shuffle(words)
    for split, count, offset in (("train", 10, 0), ("val", 3, 10), ("test", 6, 13)):
        for i in range(offset, offset + count):
            yield split, f"Reply with exactly the word {words[i]}.", words[i]
            yield (
                split,
                f"What is {i + 11} plus {i + 29}? Give just the number.",
                str(2 * i + 40),
            )
            yield (
                split,
                f"Which word comes last alphabetically, {words[i]} or zebra? Reply with one word.",
                "zebra",
            )
            yield (
                split,
                f"Extract the code from this record: name Sam, code {701 + i}, status open. Reply with only the code.",
                str(701 + i),
            )


def states(name, prompt, layers):
    full = ct.render(name, prompt)
    ids, offsets = ct.encode(name, full)
    start = full.index(prompt)
    pos = ct.span(offsets, start, start + len(prompt))
    boundaries = [(offsets[i][0] - start, offsets[i][1] - start) for i in pos]
    model, blocks = ct.models[name]
    values = {}
    from contextlib import ExitStack

    with ExitStack() as stack:
        for layer in layers:

            def read(module, args, out, layer=layer):
                values[layer] = ct.hidden(out)[0, pos].float().cpu()

            stack.enter_context(blocks[layer].register_forward_hook(read))
        model(ids, use_cache=False, logits_to_keep=1)
    return full, pos, boundaries, values


def ridge(x, y):
    ma, mb = x.mean(0), y.mean(0)
    x, y = x - ma, y - mb
    gram = x @ x.T
    gram.diagonal().add_(0.01 * gram.diagonal().mean())
    weight = x.T @ torch.linalg.solve(gram, y)
    return lambda h: (h - ma) @ weight + mb


def correct(text, answer):
    import re

    return bool(re.search(r"\b" + re.escape(answer) + r"\b", text.lower()))


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    ct.facts = json.load(open("facts.json"))
    ct.tokenizers = {
        n: AutoTokenizer.from_pretrained(PATHS[n]) for n in ("nine", "chat")
    }
    ct.models = {n: load(n) for n in ct.tokenizers}
    data = {k: [] for k in ("train", "val", "test")}
    for split, prompt, answer in examples():
        a = states("nine", prompt, A_LAYERS)
        b = states("chat", prompt, B_LAYERS)
        if a[2] == b[2]:
            data[split].append((prompt, answer, a, b))
    print("SPLITS", {k: len(v) for k, v in data.items()}, flush=True)
    train = data["train"]
    print("TOKENS", sum(len(r[2][1]) for r in train), flush=True)

    def pairs(split):
        rows = data[split]
        for i, a in enumerate(rows):
            choices = [b for b in rows if a[1] != b[1] and len(a[2][1]) == len(b[3][1])]
            if choices:
                similar = [b for b in choices if a[0].split()[:3] == b[0].split()[:3]]
                pool = similar or choices
                yield a, pool[i % len(pool)]

    val = list(pairs("val"))
    test = list(pairs("test"))
    scores = {}
    mappings = {}
    for la in A_LAYERS:
        x = torch.cat([r[2][3][la] for r in train])
        for lb in B_LAYERS:
            y = torch.cat([r[3][3][lb] for r in train])
            m = mappings[la, lb] = ridge(x, y)
            scores[la, lb] = sum(
                correct(ct.decode("chat", b[3][0], lb, b[3][1], m(a[2][3][la])), a[1])
                for a, b in val
            )
        print(
            "GRID",
            la,
            {lb: scores[la, lb] for lb in B_LAYERS},
            "of",
            len(val),
            flush=True,
        )
    la, lb = max(scores, key=scores.get)
    m = mappings[la, lb]
    fact_map, _ = ct.alignment("chat")
    print("BEST", la, lb, len(test), flush=True)
    for a, b in test:
        full, pos = b[3][:2]
        replies = {
            "donor": ct.decode("nine", a[2][0], la),
            "baseline": ct.decode("chat", full, lb),
            "self": ct.decode("chat", full, lb, pos, a[3][3][lb]),
            "fact": ct.decode("chat", full, 6, pos, fact_map(a[2][3][11])),
            "chat": ct.decode("chat", full, lb, pos, m(a[2][3][la])),
        }
        ct.emit(
            source=a[0],
            target=b[0],
            answer=a[1],
            target_answer=b[1],
            tokens=len(pos),
            replies=replies,
            hits={k: correct(v, a[1]) for k, v in replies.items()},
        )


if __name__ == "__main__":
    main()
