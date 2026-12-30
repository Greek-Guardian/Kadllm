"""Paired zero-shot base-model benchmark on fixed dataset-viewer rows."""

import argparse
import json
from pathlib import Path
import re

import torch

import base_kl as exp
from relay_decode_audit import load
from relay_graph import RelayDecoder


def hella_clean(text):
    return re.sub(
        r" +", " ", re.sub(r"\[.*?\]", "", text.strip().replace(" [title]", ". "))
    ).strip()


def examples(name, rows):
    for row in rows:
        if name == "arc":
            prefix = f"Question: {row['question']}\nAnswer:"
            yield (
                [(prefix, " " + v) for v in row["choices"]["text"]],
                row["choices"]["label"].index(row["answerKey"]),
            )
        elif name == "hella":
            title = row["activity_label"] + ": "
            prefix = hella_clean(title + row["ctx_a"] + " " + row["ctx_b"].capitalize())
            yield (
                [(prefix, " " + hella_clean(v)) for v in row["endings"]],
                int(row["label"]),
            )
        elif name == "wino":
            before, after = row["sentence"].split("_", 1)
            yield (
                [(before + row[v], after) for v in ("option1", "option2")],
                int(row["answer"]) - 1,
            )
        else:
            before, last = row["text"].rstrip().rsplit(" ", 1)
            yield [(before, " " + last)], 0


def encode(tok, context, continuation):
    text = context + continuation
    result = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = result.input_ids
    start = next(
        i for i, (_, end) in enumerate(result.offset_mapping) if end > len(context)
    )
    assert start > 0 and len(ids) > start
    return ids, start


def scores(models, rows):
    result = {label: [] for label in models}
    for start in range(0, len(rows), 24):
        batch = rows[start : start + 24]
        width = max(len(x) for x, _ in batch)
        ids = torch.tensor(
            [x + [0] * (width - len(x)) for x, _ in batch], device="cuda"
        )
        indices = [
            (i, p - 1) for i, (t, j) in enumerate(batch) for p in range(j, len(t))
        ]
        col, row = torch.tensor(indices, device="cuda").T
        gold = ids[col, row + 1, None]
        lengths = [len(x) - j for x, j in batch]
        pos = torch.arange(width, device="cuda")[None, :]
        for label, model in models.items():
            if isinstance(model, RelayDecoder):
                hidden = model.hidden(ids, pos)
                head = model.head
            else:
                hidden = model.model(ids, use_cache=False).last_hidden_state
                head = model.lm_head
            logits = head(hidden[col, row]).float()
            logprob = logits.log_softmax(-1).gather(1, gold).flatten().tolist()
            ok = (logits.argmax(-1) == gold.flatten()).tolist()
            cursor = 0
            for n in lengths:
                result[label].append(
                    (sum(logprob[cursor : cursor + n]), all(ok[cursor : cursor + n]), n)
                )
                cursor += n
    return result


@torch.inference_mode()
def main(args):
    torch.set_num_threads(2)
    a, b, bridge, tok = load()
    from diverse_relay import Relay

    mlp = Relay("mlp", 1536).cuda().eval()
    mlp.load_state_dict(
        torch.load(
            "heavy-relay-w1536-v1/best.pt", map_location="cpu", weights_only=True
        )["bridge"]
    )
    models = {
        "A": a,
        "B": b,
        "MLP": RelayDecoder(a, b, mlp).eval(),
        "Linear": RelayDecoder(a, b, bridge).eval(),
    }
    if args.root:
        import pyarrow.parquet as pq

        tasks = {
            k: pq.read_table(Path(args.root) / f"{k}.parquet").to_pylist()
            for k in ("arc", "hella", "wino", "lambada")
        }
    else:
        tasks = json.loads(Path("relay-base-bench-rows.json").read_text())
    for name, records in tasks.items():
        rows = records[args.shard :: args.shards]
        encoded = []
        groups = []
        for variants, gold in examples(name, rows):
            start = len(encoded)
            encoded.extend(encode(tok, x, y) for x, y in variants)
            groups.append((start, len(encoded), gold, variants))
        result = scores(models, encoded)
        for label, values in result.items():
            correct = []
            for start, end, gold, variants in groups:
                if name == "lambada":
                    correct.append(values[start][1])
                else:
                    option_scores = [
                        v[0] / len(t[1].strip()) if name in ("arc", "hella") else v[0]
                        for v, t in zip(values[start:end], variants)
                    ]
                    correct.append(
                        max(range(len(option_scores)), key=option_scores.__getitem__)
                        == gold
                    )
            exp.emit(
                "base_bench",
                task=name,
                model=label,
                correct=sum(correct),
                n=len(correct),
                per_row=correct,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    main(p.parse_args())
