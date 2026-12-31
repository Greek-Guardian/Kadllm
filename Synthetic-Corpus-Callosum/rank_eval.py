"""Two-shot Answer protocol for mid-layer rank evaluations."""

import argparse
import hashlib
from decimal import Decimal
import json
from pathlib import Path
import re
import string

SQUAD_DEMO = (
    "Extract the exact short answer from the passage.\n\n"
    "Passage: The Eiffel Tower is located in Paris, France.\nQuestion: Where is the Eiffel Tower located?\nAnswer: Paris, France\n\n"
    "Passage: Water boils at 100 degrees Celsius at standard pressure.\nQuestion: At what temperature does water boil?\nAnswer: 100 degrees Celsius\n\n"
    "Passage: Marie Curie won the Nobel Prize in Physics in 1903.\nQuestion: When did Marie Curie win the Nobel Prize in Physics?\nAnswer: 1903\n\n"
)
GSM_DEMO = (
    "Solve the math problem step by step and end with 'Answer: <number>'.\n\n"
    "Question: Tom has 3 apples and buys 4 more. How many apples does he have?\n"
    "Solution: Tom starts with 3 apples and buys 4 more, so 3 + 4 = 7.\nAnswer: 7\n\n"
    "Question: A box holds 6 pencils. How many pencils are in 5 boxes?\n"
    "Solution: 5 boxes times 6 pencils per box is 5 * 6 = 30.\nAnswer: 30\n\n"
)
MATH_DEMO = (
    "Solve the math problem step by step and end with 'Answer: <expression>'.\n\n"
    "Problem: What is the value of $2x + 3$ when $x = 4$?\n"
    "Solution: Substituting $x = 4$, we get $2(4) + 3 = 8 + 3 = 11$.\nAnswer: 11\n\n"
    "Problem: Simplify $\\frac{6}{9}$.\n"
    "Solution: Dividing numerator and denominator by 3 gives $\\frac{2}{3}$.\nAnswer: \\frac{2}{3}\n\n"
)

RULES = {
    "squad": (64, re.compile(r"\n")),
    "gsm8k": (256, re.compile(r"Answer:[^\n]*\n|\nQuestion:")),
    "math500": (384, re.compile(r"Answer:[^\n]*\n|\nProblem:")),
}


def prompts(task, data):
    seen = set()
    for row in data:
        q = row["question"]
        ctx = row.get("context", "")
        key = ctx or q
        if key in seen:
            continue
        seen.add(key)
        if task == "gsm8k":
            prompt = GSM_DEMO + f"Question: {q}\nSolution:"
        elif task == "math500":
            prompt = MATH_DEMO + f"Problem: {q}\nSolution:"
        else:
            prompt = SQUAD_DEMO + f"Passage: {ctx}\nQuestion: {q}\nAnswer:"
        yield prompt, row["gold"]
        if len(seen) == 256:
            return


def normalize(text):
    s = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def score(task, text, gold):
    if task == "squad":
        pred = text.split("\n", 1)[0].strip()
        return pred, normalize(pred) in {normalize(a) for a in gold}
    block = re.split(r"\n(?:Question|Problem):", text, maxsplit=1)[0]
    matches = re.findall(r"Answer:[ \t]*([^\n]+)", block) or re.findall(
        r"####[ \t]*([^\n]+)", block
    )
    if not matches:
        return None, False
    pred = matches[-1].strip()
    if task == "gsm8k":
        # Compare the displayed quantity. GSM8K percent answers use percentage points.
        match = re.fullmatch(
            r"\$?([+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+))\s*(?:%|[a-zA-Z]+(?: [a-zA-Z]+)*)?\.?",
            pred,
        )
        if not match:
            return None, False
        value = match[1].replace(",", "")
        return value, Decimal(value) == Decimal(str(gold).replace(",", ""))
    from math_verify import parse, verify

    ref = parse("$" + str(gold).strip("$") + "$")
    hyp = parse("$" + pred.strip("$") + "$")
    return pred, bool(ref and hyp and verify(ref, hyp))


def main():
    import torch
    from layer_relay.alignment import load_aligner
    from layer_relay.architectures import load_model
    from layer_relay.artifacts import load_bridge
    from layer_relay.engine import enable_strict
    from layer_relay.inference import RelayDecoder

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("donor", "reader", "bridge", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--task", choices=RULES, default="gsm8k")
    p.add_argument("--data", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--donor-device")
    p.add_argument("--limit", type=int, default=256, choices=range(1, 257), metavar="N")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output file")
    if args.task == "gsm8k":
        from gsm8k import read

        data = [
            dict(
                question=x["question"],
                gold=x["answer"].rsplit("####", 1)[1].strip().replace(",", ""),
            )
            for x in read("test", args.data)
        ]
    else:
        if not args.data:
            p.error("Supply a JSONL file")
        data = [json.loads(line) for line in args.data.read_text().splitlines()]
    items = list(prompts(args.task, data))
    if len(items) < max(8, args.limit):
        p.error("Insufficient unique examples")
    if args.task == "gsm8k":
        raw = json.dumps([p for p, _ in items], ensure_ascii=False).encode()
        if (
            hashlib.sha256(raw).hexdigest()
            != "e8bc2534a16174e3d33047656e1463c888a92e4595d16e5974059595d6d10c57"
        ):
            raise ValueError("GSM8K prompt identity mismatch")
    enable_strict()
    align = load_aligner(args.donor, args.reader)
    if getattr(align, "profile", None) != "paper-v1-gemma-qwen27":
        p.error("Expected the Gemma 31B to Qwen 27B paper profile")
    a, b = [load_model(path, dtype=torch.float32) for path in (args.donor, args.reader)]
    bridge, meta = load_bridge(args.bridge, a, b, align)
    if (meta["donor_cut"], meta["reader_cut"]) != (30, 32):
        p.error("Expected cuts 30/32")
    if meta.get("separate_bias"):
        # The rank evaluation used F.linear for both factors including bias.
        bridge = torch.nn.Sequential(*bridge).eval()
    decoder = RelayDecoder(a, b, bridge, align, 30, 32)
    decoder.to(args.device, args.donor_device)
    del a, b
    if set(decoder.eos) != {248044, 248046}:
        raise ValueError("Unexpected stop IDs")
    cap, boundary = RULES[args.task]
    errors = []
    for prompt, _ in items[:8]:
        check = decoder.generate(prompt, 8)
        errors.extend(t["logp_error"] for t in check["trace"])
        if any(not t["logp_error"] < 0.08 for t in check["trace"]):
            raise RuntimeError("Cold replay failed")
    print(json.dumps(dict(cold_checks=len(errors), max_error=max(errors))), flush=True)
    correct = 0
    with args.output.open("x") as f:
        for idx, (prompt, gold) in enumerate(items[: args.limit]):
            result = decoder.generate(prompt, cap, check_cache=False, boundary=boundary)
            text = align.reader.decode(result["tokens"], skip_special_tokens=True)
            pred, hit = score(args.task, text, gold)
            correct += hit
            print(
                json.dumps(
                    dict(
                        task=args.task,
                        idx=idx,
                        gold=gold,
                        text=text,
                        pred=pred,
                        correct=hit,
                        stop=result["stop"],
                        tokens=result["tokens"],
                    )
                ),
                file=f,
                flush=True,
            )
    print(
        json.dumps(
            dict(correct=correct, total=args.limit, accuracy=correct / args.limit)
        )
    )


if __name__ == "__main__":
    main()
