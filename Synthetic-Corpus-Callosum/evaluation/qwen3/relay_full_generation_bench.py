"""Sharded four-way free generation on math and reading comprehension."""

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import random
import re
import string

import pyarrow.parquet as pq
import torch

import base_kl as exp
from diverse_relay import Relay
from relay_decode_audit import load
from relay_graph import RelayDecoder
from relay_math_bench import MODES, NUMBER, decode, forward_native
from transformers.cache_utils import DynamicCache


ANSWER = re.compile(r"(?m)^[ \t]*####[ \t]*(\S[^\n]*)")
INLINE_ANSWER = re.compile(r"(?<!#)####[ \t]*([^\n]+)")
BOX = re.compile(r"\\boxed\s*\{")


def normalize(text):
    words = re.sub(
        r"\b(a|an|the)\b",
        " ",
        text.lower().translate(str.maketrans("", "", string.punctuation)),
    )
    return words.split()


def squad_score(golds, pred):
    if pred is None:
        return False, 0.0
    pred = normalize(pred)
    exact = False
    f1 = 0.0
    for gold in map(normalize, golds):
        exact |= gold == pred
        overlap = sum((Counter(gold) & Counter(pred)).values())
        f1 = max(
            f1,
            2 * overlap / max(1, len(gold) + len(pred)),
            float(gold == pred and not gold),
        )
    return exact, f1


def grade_math(gold, pred):
    from math_verify import LatexExtractionConfig, ExprExtractionConfig, parse, verify

    if pred is None:
        return False

    def clean(s):
        return s.strip().strip("$").strip().removesuffix(".")

    if clean(gold) == clean(pred):
        return True
    configs = [LatexExtractionConfig(), ExprExtractionConfig()]
    wrapped_gold = rf"$\boxed{{{clean(gold)}}}$"
    wrapped_pred = rf"$\boxed{{{clean(pred)}}}$"
    try:
        return bool(
            verify(
                parse(wrapped_gold, extraction_config=configs, parsing_timeout=2),
                parse(wrapped_pred, extraction_config=configs, parsing_timeout=2),
                timeout_seconds=2,
            )
        )
    except Exception:
        return False


def complete_answer(task, text, pred):
    if pred is not None:
        return pred
    marks = INLINE_ANSWER.findall(text)
    if marks:
        return marks[-1].strip()
    if task != "math500":
        return None
    # A balanced final LaTeX box is also a conventional answer marker.
    answer = None
    for mark in BOX.finditer(text):
        depth = 1
        for i in range(mark.end(), len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                answer = text[mark.end() : i]
                break
    return answer


def rescore_logs(root, output):
    with output.open("w", encoding="utf-8") as stream:
        for path in sorted(root.glob("relay-expanded-gen-*.log")):
            for line in path.open():
                if not line.startswith("RESULT "):
                    continue
                record = json.loads(line[7:])
                if record["stage"] != "full_gen":
                    continue
                task = record["task"]
                if task in ("squad", "math500") and record["pred"] is None:
                    pred = complete_answer(task, record["text"], None)
                    record["pred"] = pred
                    if task == "squad":
                        record["correct"], record["f1"] = squad_score(
                            record["gold"], pred
                        )
                    else:
                        record["correct"] = grade_math(record["gold"], pred)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def dataset(root, task, examples):
    if task == "squad":
        rows = pq.read_table(root / "squad.parquet").to_pylist()
        for index in sorted(random.Random(118).sample(range(len(rows)), 512)):
            r = rows[index]
            prompt = (
                "Answer using only the passage. Explain briefly which sentence supports your answer. "
                "End with #### followed by the answer text.\n\n"
                f"Passage: {r['context']}\nQuestion: {r['question']}\nSolution:"
            )
            yield index, r["question"], r["answers"]["text"], prompt, r["context"]
        return
    rows = [json.loads(l) for l in (root / f"{task}.jsonl").read_text().splitlines()]
    for i, r in enumerate(rows):
        if task == "math500":
            question = r["problem"]
            prefix = (
                "Solve this math problem step by step. End with a new line beginning with #### "
                "followed by the exact final answer, using LaTeX if needed.\n\n"
                "Question: Solve for x: 2x+3=11.\nSolution: Subtract 3 to get 2x=8, "
                "then divide by 2.\n#### 4\n\n"
            )
            gold = r["answer"]
        elif task == "gsm8k":
            question = r["question"]
            gold = str(
                Decimal(r["answer"].rsplit("####", 1)[1].strip().replace(",", ""))
            )
            prefix = examples
        else:
            question = r["Body"] + " " + r["Question"]
            gold = str(Decimal(str(r["Answer"])))
            prefix = examples
        yield i, question, gold, prefix + f"Question: {question}\nSolution:", ""


def runners(a, b, bridge):
    mlp = Relay("mlp", 1536).cuda().eval()
    mlp.load_state_dict(
        torch.load(
            "heavy-relay-w1536-v1/best.pt", map_location="cpu", weights_only=True
        )["bridge"]
    )
    for label, model in zip(MODES[:2], (a, b)):

        def run(ids, pos, mask, cache, model=model):
            return forward_native(model, ids, pos, mask, cache)

        yield label, (model.config,), run
    for label, projection in zip(MODES[2:], (mlp, bridge)):
        model = RelayDecoder(a, b, projection).eval()

        def run(ids, pos, mask, ca, cb, model=model):
            return model(ids, pos, ca, cb, mask=mask)

        yield label, (a.config, b.config), run


@torch.inference_mode()
def main(args):
    torch.set_num_threads(2)
    a, b, bridge, tok = load()
    root = Path(args.root)
    demos = json.loads(Path("relay-math-rows.json").read_text())["train"]
    prefix = "Solve each math word problem step by step. End with #### followed by the numeric answer.\n\n"
    for demo in demos:
        answer = re.sub(r"<<.*?>>", "", demo["answer"])
        prefix += f"Question: {demo['question']}\nSolution: {answer}\n\n"
    backends = list(runners(a, b, bridge))
    for task in ("gsm8k", "svamp", "squad", "math500"):
        rows = list(dataset(root, task, prefix))[args.shard :: args.shards]
        jobs = [
            (len(ids), ids, r)
            for r in rows
            for ids in [tok.encode(r[3], add_special_tokens=False)]
        ]
        jobs.sort(key=lambda j: j[0])
        steps = 512 if task == "math500" else 160 if task == "squad" else 256
        pattern = ANSWER if task in ("math500", "squad") else NUMBER
        batch_size = 32 if task == "math500" else 48
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start : start + batch_size]
            for mode, configs, run in backends:
                caches = [DynamicCache(config=c) for c in configs]
                outputs = decode(
                    run, caches, tok, [j[1] for j in batch], "cuda", steps, pattern
                )
                for (_, _, (i, question, gold, _, context)), (
                    text,
                    pred,
                    length,
                    stop,
                ) in zip(batch, outputs):
                    if task in ("squad", "math500"):
                        pred = complete_answer(task, text, pred)
                    if task == "squad":
                        correct, f1 = squad_score(gold, pred)
                    elif task == "math500":
                        correct, f1 = grade_math(gold, pred), None
                    else:
                        correct, f1 = pred is not None and Decimal(gold) == pred, None
                    exp.emit(
                        "full_gen",
                        task=task,
                        model=mode,
                        row=i,
                        question=question,
                        gold=gold,
                        pred=None if pred is None else str(pred),
                        correct=correct,
                        f1=f1,
                        tokens=length,
                        stop=stop,
                        text=text,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="relay-expanded-data")
    p.add_argument("--shard", type=int)
    p.add_argument("--rescore", type=Path)
    p.add_argument("--shards", type=int, default=8)
    args = p.parse_args()
    if args.rescore:
        rescore_logs(Path("."), args.rescore)
    else:
        if args.shard is None:
            p.error("--shard is required for generation")
        main(args)
