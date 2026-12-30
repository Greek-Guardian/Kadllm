"""Paired free-form grade-school math generation for native and relay models."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import re

import torch
from transformers.cache_utils import DynamicCache

import base_kl as exp
from diverse_relay import Relay
from relay_decode_audit import load
from relay_graph import RelayDecoder


MODES = ("native_a", "native_b", "mlp", "linear")
NUMBER = re.compile(
    r"(?m)^\s*####[ \t]*\$?([+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+))(?![\d,.])"
)
NEXT = re.compile(r"(?m)^Question:")
STEPS = 256
BATCH = 16


def trim(text, answer_pattern=NUMBER):
    nxt = NEXT.search(text)
    if nxt:
        text = text[: nxt.start()]
    answer = answer_pattern.search(text)
    if answer:
        text = (
            text[: text.find("\n", answer.end())]
            if "\n" in text[answer.end() :]
            else text
        )
    return text.rstrip(), answer


def forward_native(model, ids, pos, mask, cache):
    h = model.model.embed_tokens(ids)
    rotary = model.model.rotary_emb(h, pos)
    for block in model.model.layers:
        h = block(
            h,
            attention_mask=mask,
            position_ids=pos,
            position_embeddings=rotary,
            past_key_values=cache,
        )
    return model.lm_head(model.model.norm(h[:, -1:]))


def decode(run, caches, tok, prompts, device, steps=STEPS, answer_pattern=NUMBER):
    lengths = torch.tensor([len(x) for x in prompts], device=device)
    width = max(map(len, prompts))
    pad = tok.eos_token_id
    ids = torch.tensor([[pad] * (width - len(x)) + x for x in prompts], device=device)
    positions = torch.arange(width, device=device)
    left = width - lengths
    pos = (positions[None, :] - left[:, None]).clamp_min(0)
    valid = positions[None, :] >= left[:, None]
    causal = positions[:, None] >= positions[None, :]
    mask = (valid[:, None, :] & causal[None, :, :]) | (
        positions[:, None] == positions[None, :]
    )
    logits = run(ids, pos, mask[:, None, :, :], *caches)
    output = torch.empty((len(prompts), steps), device=device, dtype=torch.long)
    alive = [True] * len(prompts)
    final = [None] * len(prompts)
    reasons = ["limit"] * len(prompts)
    for j in range(steps):
        token = logits.argmax(-1)
        output[:, j : j + 1] = token
        if (j + 1) % 8 == 0 or j == steps - 1:
            for k, row in enumerate(output[:, : j + 1].tolist()):
                if not alive[k]:
                    continue
                if pad in row:
                    reasons[k] = "eos"
                    row = row[: row.index(pad)]
                    alive[k] = False
                string = tok.decode(row)
                text, mark = trim(string, answer_pattern)
                if NEXT.search(string) or (mark and "\n" in string[mark.end() :]):
                    alive[k] = False
                    reasons[k] = "answer" if mark else "next_question"
                if not alive[k] or j == steps - 1:
                    final[k] = text
            if not any(alive):
                break
        if j + 1 < steps:
            mask = (
                torch.arange(width + j + 1, device=device)[None, :] >= left[:, None]
            )[:, None, None, :]
            logits = run(token, (lengths + j)[:, None], mask, *caches)
    for j, completion in enumerate(final):
        text, match = trim(completion, answer_pattern)
        pred = match.group(1).strip() if match else None
        if answer_pattern is NUMBER and pred is not None:
            pred = Decimal(pred.replace(",", ""))
        yield text, pred, len(tok.encode(text, add_special_tokens=False)), reasons[j]


@torch.inference_mode()
def main(args):
    torch.set_num_threads(2)
    a, b, linear, tok = load()
    data = json.loads(Path(args.data).read_text())
    prefix = "Solve each math word problem step by step. End with #### followed by the numeric answer.\n\n"
    for demo in data["train"]:
        answer = re.sub(r"<<.*?>>", "", demo["answer"])
        prefix += f"Question: {demo['question']}\nSolution: {answer}\n\n"
    if args.model.startswith("native"):
        model = a if args.model == "native_a" else b
        configs = (model.config,)

        def run(ids, pos, mask, cache):
            return forward_native(model, ids, pos, mask, cache)
    else:
        bridge = linear
        if args.model == "mlp":
            bridge = Relay("mlp", 1536).cuda().eval()
            bridge.load_state_dict(
                torch.load(
                    "heavy-relay-w1536-v1/best.pt",
                    map_location="cpu",
                    weights_only=True,
                )["bridge"]
            )
        model = RelayDecoder(a, b, bridge).eval()
        configs = (a.config, b.config)

        def run(ids, pos, mask, ca, cb):
            return model(ids, pos, ca, cb, mask=mask)

    for task in ("gsm8k", "svamp"):
        tasks = []
        for r in data[task][args.shard :: args.shards]:
            if task == "gsm8k":
                question = r["question"]
                gold = Decimal(
                    r["answer"].rsplit("####", 1)[1].strip().replace(",", "")
                )
            else:
                question = r["Body"] + " " + r["Question"]
                gold = Decimal(str(r["Answer"]))
            tasks.append((r["row"], question, gold))
        for start in range(0, len(tasks), BATCH):
            batch = tasks[start : start + BATCH]
            inputs = [
                tok.encode(
                    prefix + f"Question: {q}\nSolution:", add_special_tokens=False
                )
                for _, q, _ in batch
            ]
            caches = [DynamicCache(config=c) for c in configs]
            for (row, question, gold), (text, pred, length, stop) in zip(
                batch, decode(run, caches, tok, inputs, "cuda")
            ):
                exp.emit(
                    "math",
                    task=task,
                    model=args.model,
                    row=row,
                    question=question,
                    gold=str(gold),
                    pred=None if pred is None else str(pred),
                    correct=pred == gold,
                    tokens=length,
                    stop=stop,
                    text=text,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODES)
    p.add_argument("--data", default="relay-math-rows.json")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=2)
    main(p.parse_args())
