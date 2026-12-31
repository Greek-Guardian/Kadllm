"""Rebuild and evaluate the Table 4 Qwenlet GSM8K slice."""

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

import torch
from qwenlet import forward, load_pair

SHA = {
    "train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
BOUNDARY = re.compile(r"^\s*(?:question|passage|problem|Q)\s*:", re.I | re.M)
FINAL = re.compile(
    r"^\s*(?:final answer\s*:|answer\s*:|(?:the )?answer is\s*:?|#{3,})\s*\$?(-?\d[\d,]*(?:\.\d+)?)\s*\.?\s*$",
    re.I | re.M,
)


def read(split, directory):
    if directory:
        data = (directory / f"{split}.jsonl").read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl"
        with urlopen(url, timeout=60) as r:
            data = r.read()
    if hashlib.sha256(data).hexdigest() != SHA[split]:
        raise ValueError(f"GSM8K {split} checksum mismatch")
    return [json.loads(line) for line in data.splitlines()]


def answer(text):
    matches = FINAL.findall(BOUNDARY.split(text, 1)[0].strip())
    return matches[-1].replace(",", "") if matches else None


def inputs(directory, donor, reader):
    train = read("train", directory)
    demos = ""
    for i in (0, 5, 11, 19):
        row = train[i]
        solution = re.sub(r"<<.*?>>", "", row["answer"])
        demos += f"Question: {row['question']}\nSolution: {solution}\n\n"
    # Eligibility was frozen before changing the answer format.
    old = (
        "Solve each math word problem step by step. End with #### followed by the numeric answer.\n\n"
        + demos
    )
    new = (
        'Solve each problem step by step. Write the final number alone after "Answer:".\n\n'
        + demos.replace("####", "Answer:")
    )
    seen = set()
    rows = []
    for i, row in enumerate(read("test", directory)):
        question = row["question"]
        if question in seen:
            continue
        seen.add(question)
        suffix = f"Question: {question}\nSolution:"
        if len(reader.encode(old + suffix, add_special_tokens=False)) > 1152:
            continue
        ids = reader.encode(new + suffix, add_special_tokens=False)
        if (
            ids != donor.encode(new + suffix, add_special_tokens=False)
            or len(ids) >= 1536
        ):
            raise ValueError("Incompatible prompt")
        rows.append(
            (i, ids, row["answer"].rsplit("####", 1)[1].strip().replace(",", ""))
        )
    if len(rows) < 320:
        raise ValueError("Insufficient eligible examples")
    return rows


@torch.inference_mode()
def generate(pair, ids, device, check=False):
    a, b, bridge, _, tok = pair
    past = (None, None)
    tokens = []
    errors = []
    stop = "length"
    for step in range(512):
        logits, past = forward(
            a,
            b,
            bridge,
            torch.tensor([ids if not step else tokens[-1:]], device=device),
            past,
        )
        if any(cache.get_seq_length() != len(ids) + step for cache in past):
            raise RuntimeError("KV length mismatch")
        token = int(logits.argmax())
        if check and step < 8:
            cold, _ = forward(a, b, bridge, torch.tensor([ids + tokens], device=device))
            err = abs(float((logits.log_softmax(-1) - cold.log_softmax(-1))[0, token]))
            if int(cold.argmax()) != token or not err <= 0.08:
                raise RuntimeError(f"Cache replay failed at {step}, error {err}")
            errors.append(err)
        tokens.append(token)
        text = tok.decode(tokens, skip_special_tokens=True)
        if token == tok.eos_token_id:
            stop = "eos"
            break
        if BOUNDARY.search(text) or (
            "\n" in text.lstrip() and text.endswith("\n") and answer(text)
        ):
            stop = "boundary"
            break
    return dict(
        tokens=tokens, text=text, pred=answer(text), stop=stop, cache_errors=errors
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models")
    p.add_argument("--data", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    if not 0 <= args.shard < args.shards <= 256:
        p.error("Invalid shard")
    device = torch.device("cuda")
    pair = load_pair("qwenlet-r64", args.models, device)
    rows = inputs(args.data, *pair[-2:])
    for i, ids, _ in rows[20:28]:
        result = generate(pair, ids, device, True)
        print("cache", i, max(result["cache_errors"]), flush=True)
    correct = total = 0
    with args.output.open("x") as f:
        for i, ids, gold in rows[64:320][args.shard :: args.shards]:
            result = generate(pair, ids, device)
            hit = result["pred"] is not None and Decimal(result["pred"]) == Decimal(
                gold
            )
            print(
                json.dumps(dict(index=i, gold=gold, correct=hit, **result)),
                file=f,
                flush=True,
            )
            correct += hit
            total += 1
    print(json.dumps(dict(correct=correct, total=total, accuracy=correct / total)))


if __name__ == "__main__":
    main()
