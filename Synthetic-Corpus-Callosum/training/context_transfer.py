"""Test in-context fact transfer and chat prefill using the cached Plato fit."""

import json
import sys
from contextlib import nullcontext

import torch
from transformers import AutoTokenizer

from plato import PATHS, cache, fit, load


def hidden(out):
    return out[0] if isinstance(out, tuple) else out


def encode(name, text):
    tok = tokenizers[name]
    result = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return torch.tensor([result.input_ids], device="cuda"), result.offset_mapping


def span(offsets, start, end):
    return [i for i, (a, b) in enumerate(offsets) if b > start and a < end]


def capture(name, text, layer):
    model, blocks = models[name]
    ids, offsets = encode(name, text)
    saved = []

    def read(module, args, out):
        saved.append(hidden(out)[0].clone())

    with blocks[layer].register_forward_hook(read):
        model(ids, use_cache=False, logits_to_keep=1)
    return saved[0], offsets


def decode(name, text, layer, positions=None, values=None, count=12):
    model, blocks = models[name]
    ids, _ = encode(name, text)
    calls = []

    def patch(module, args, out):
        if calls:
            return out
        calls.append(True)
        h = hidden(out).clone()
        assert h.shape[1] == ids.shape[1]
        h[0, positions] = values.to(h)
        return (h, *out[1:]) if isinstance(out, tuple) else h

    hook = blocks[layer].register_forward_hook(patch) if positions else nullcontext()
    with hook:
        output = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=count,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizers[name].eos_token_id,
        )
    return tokenizers[name].decode(output[0, ids.shape[1] :], skip_special_tokens=True)


def alignment(name):
    a, b = cache("nine"), cache(name)
    rows = [
        i
        for i, row in enumerate(facts)
        if row["split"] == "train"
        and all(
            c["answers"][i] >= 0 and c["answers"][i] == c["preds"][i] for c in (a, b)
        )
    ]
    return fit(a["keys"][11][rows], b["keys"][6][rows]), len(rows)


def render(name, user):
    return tokenizers[name].apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def emit(**result):
    print("RESULT", json.dumps(result, ensure_ascii=False), flush=True)


@torch.inference_mode()
def main():
    global facts, models, tokenizers
    torch.set_num_threads(6)
    facts = json.load(open("facts.json"))
    tokenizers = {
        n: AutoTokenizer.from_pretrained(PATHS[n]) for n in ("nine", "base", "chat")
    }
    models = {n: load(n) for n in tokenizers}
    base_map, base_n = alignment("base")
    chat_map, chat_n = alignment("chat")
    emit(base_fit=base_n, chat_fit=chat_n)

    if "--directory" in sys.argv:
        for company in ("Mavotek", "Nerivox", "Zelvanta", "Talunex"):
            short = f"Company: {company} | Headquarters:"
            _, offsets = encode("base", short)
            start = short.index(company)
            target = span(offsets, start, start + len(company))[-1]
            baseline = decode("base", short, 6, count=1)
            for city in ("Paris", "Tokyo"):
                long = f"Fictional company directory\nCompany: {company} | Headquarters: {city}\n{short}"
                key, offsets = capture("nine", long, 11)
                start = long.rindex(company)
                source = span(offsets, start, start + len(company))[-1]
                own, own_offsets = capture("base", long, 6)
                own_source = span(own_offsets, start, start + len(company))[-1]
                emit(
                    self_swap=decode(
                        "base", short, 6, [target], own[own_source : own_source + 1], 1
                    ),
                    company=company,
                    city=city,
                    baseline=baseline,
                    donor=decode("nine", long, 11, count=1),
                    control=decode("base", long, 6, count=1),
                    single=decode(
                        "base",
                        short,
                        6,
                        [target],
                        base_map(key[source : source + 1].cpu()),
                        1,
                    ),
                    source_pos=source,
                    target_pos=target,
                )

        return

    for company in ("Mavotek", "Nerivox", "Zelvanta", "Talunex"):
        short = f"The company {company} is headquartered in"
        _, offsets = encode("base", short)
        start = short.index(company)
        target = span(offsets, start, start + len(company))[-1]
        baseline = decode("base", short, 6, count=1)
        for city in ("Paris", "Tokyo"):
            long = f"In this fictional directory, {company} is a company based in {city}. {short}"
            key, offsets = capture("nine", long, 11)
            start = long.rindex(company)
            source = span(offsets, start, start + len(company))[-1]
            emit(
                company=company,
                city=city,
                baseline=baseline,
                donor=decode("nine", long, 11, count=1),
                control=decode("base", long, 6, count=1),
                single=decode(
                    "base",
                    short,
                    6,
                    [target],
                    base_map(key[source : source + 1].cpu()),
                    1,
                ),
                source_pos=source,
                target_pos=target,
            )

    for source_user, target_user in [
        ("Reply with exactly the word apple.", "Reply with exactly the word lemon."),
        ("What is the capital of France?", "What is the capital of Japan?"),
        ("Translate the word cat to Spanish.", "Translate the word dog to Spanish."),
        (
            "What is 7 plus 8? Give just the number.",
            "What is 2 plus 3? Give just the number.",
        ),
    ]:
        donor = render("nine", source_user)
        source_chat = render("chat", source_user)
        recipient = render("chat", target_user)
        key, offsets = capture("nine", donor, 11)
        start = donor.index(source_user)
        source = span(offsets, start, start + len(source_user))
        own, offsets = capture("chat", source_chat, 6)
        start = source_chat.index(source_user)
        own_pos = span(offsets, start, start + len(source_user))
        _, offsets = encode("chat", recipient)
        start = recipient.index(target_user)
        target = span(offsets, start, start + len(target_user))
        assert len(source) == len(target) == len(own_pos), (source, own_pos, target)
        emit(
            source_user=source_user,
            target_user=target_user,
            positions=target,
            donor=decode("nine", donor, 11),
            baseline=decode("chat", recipient, 6),
            source_baseline=decode("chat", source_chat, 6),
            self_swap=decode("chat", recipient, 6, target, own[own_pos]),
            cross_swap=decode(
                "chat", recipient, 6, target, chat_map(key[source].cpu())
            ),
            reverse_order=decode(
                "chat", recipient, 6, target, chat_map(key[source[::-1]].cpu())
            ),
        )


if __name__ == "__main__":
    main()
