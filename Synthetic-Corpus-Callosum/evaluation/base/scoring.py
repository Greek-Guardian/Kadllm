import re, string, random, json
from collections import Counter
from decimal import Decimal
from pathlib import Path
import pyarrow.parquet as pq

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


NUMBER = re.compile(
    r"(?m)^\s*####[ \t]*\$?([+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+))(?![\d,.])"
)

NEXT = re.compile(r"(?m)^Question:")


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
