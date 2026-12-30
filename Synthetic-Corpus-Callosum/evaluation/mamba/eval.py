from scoring import *
from mamba_pair import Pair
import sys, torch

key, mode, shard, parts = sys.argv[1:]
shard, parts = int(shard), int(parts)
from resume_guard import claim
import scoring
_result_path = Path(f"{key}-{mode}-{shard}.jsonl")
_result_lock = claim(_result_path, [key + ".pt", "inputs.json", __file__, scoring.__file__, Path(__file__).with_name("mamba_pair.py")], sys.argv[1:])
pair = Pair(key, mode == "relay")
bt, head = pair.bt, pair.head


def t(ids):
    return torch.tensor([ids], device="cuda")


def full(ids):
    return pair.run(ids)[0]


def gen(ids, limit, pattern):
    h, cache = pair.run(ids, cached=True)
    out = []
    stop = "limit"
    for n in range(limit):
        token = int(head(h[:, -1:]).masked_fill(pair.invalid, -torch.inf).argmax())
        if pattern and token == bt.eos_token_id:
            stop = "eos"
            break
        out.append(token)
        if pattern and (n + 1) % 8 == 0:
            txt = bt.decode(out)
            _, mark = trim(txt, pattern)
            if NEXT.search(txt) or (mark and "\n" in txt[mark.end() :]):
                stop = "answer" if mark else "next_question"
                break
        if n + 1 == limit:
            break
        h, cache = pair.run([token], cache, cached=True)
    return out, stop


@torch.inference_mode()
def main():
    data = json.load(open("inputs.json"))
    f = _result_path
    seen = {
        (x["task"], x["index"])
        for l in (f.read_text().splitlines() if f.exists() else [])
        for x in [json.loads(l)]
    }
    with f.open("a", buffering=1) as stream:
        for task, rows in data.items():
            for n, row in enumerate(rows):
                if n % parts != shard or (task, n) in seen:
                    continue
                v = dict(task=task, index=n, step=pair.step)
                if task in ("arc", "hella", "wino", "lambada"):
                    choices, gold = row
                    scores = []
                    for ctx, cont in choices:
                        ids, start = encode(bt, ctx, cont)
                        logits = head(full(ids)[:, start - 1 : -1]).float()[0]
                        targets = t(ids[start:])[0]
                        exact = logits.argmax(-1).equal(targets)
                        sc = (
                            logits.log_softmax(-1)
                            .gather(-1, targets[:, None])
                            .sum()
                            .item()
                        )
                        scores.append(
                            sc / len(cont.strip()) if task in ("hella", "arc") else sc
                        )
                    pred = max(range(len(scores)), key=scores.__getitem__)
                    v.update(
                        gold=gold,
                        pred=pred,
                        correct=exact if task == "lambada" else pred == gold,
                    )
                elif task == "articles":
                    ids = bt.encode(row["prompt"], add_special_tokens=False)
                    out, stop = gen(ids, 256, None)
                    v.update(**row, output=bt.decode(out), tokens=out, stop=stop)
                else:
                    orig, question, gold, prompt, _ = row
                    pat = ANSWER if task in ("math500", "squad") else NUMBER
                    out, stop = gen(
                        bt.encode(prompt, add_special_tokens=False),
                        {"math500": 512, "squad": 160}.get(task, 256),
                        pat,
                    )
                    text, mark = trim(bt.decode(out), pat)
                    pred = mark.group(1).strip() if mark else None
                    if task in ("math500", "squad"):
                        pred = complete_answer(task, text, pred)
                        if task == "math500":
                            correct = grade_math(gold, pred)
                        else:
                            correct, v["f1"] = squad_score(gold, pred)
                    else:
                        correct = pred is not None and Decimal(
                            pred.replace(",", "")
                        ) == Decimal(gold)
                    v.update(
                        orig=orig,
                        question=question,
                        gold=gold,
                        pred=pred,
                        correct=correct,
                        output=text,
                        stop=stop,
                    )
                stream.write(json.dumps(v, ensure_ascii=False) + "\n")


main()
