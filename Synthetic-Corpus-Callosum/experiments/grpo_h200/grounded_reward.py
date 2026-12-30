"""Training-only reward shaping; the benchmark parser and grader stay frozen."""

import math
import operator
import re
from collections import Counter
from scoring import ANSWER, complete_answer, grade_math, normalize, squad_score, trim

# Only single, explicit, terminal answer statements are eligible as weak supervision.
ANSWER_CLAIM = re.compile(
    r"(?:^|[.!?]\s+|\n)\s*(?:the (?:final |correct )?answer (?:is|was)|(?:final )?answer\s*:)\s*([^\n.!?]{1,110})(?=[.!?\n]|$)",
    re.I,
)
ARITHMETIC = re.compile(
    r"(?<![\w.])(-?\d{1,5})\s*([+*/×÷-])\s*(-?\d{1,5})\s*=\s*(-?\d{1,8})(?!\w|\.\d)"
)
OPS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "×": operator.mul,
    "/": operator.truediv,
    "÷": operator.truediv,
}


def intermediate(text, *, reference=False):
    s = (
        text.replace("\\times", "×")
        .replace("\\cdot", "×")
        .replace("\\div", "÷")
        .replace("$", "")
    )
    valid = set()
    matcher = (
        re.compile(ARITHMETIC.pattern.replace(r"(?!\w|\.\d)", r"(?![\w.])"))
        if reference
        else ARITHMETIC
    )
    for aa, op, bb, cc in matcher.findall(s):
        a, b, c = map(int, (aa, bb, cc))
        if op in "/÷" and b == 0:
            continue
        if math.isclose(OPS[op](a, b), c, rel_tol=0, abs_tol=1e-9):
            valid.add((a, {"×": "*", "÷": "/"}.get(op, op), b, c))
    return valid


def statement(text):
    # Reject conflicting candidates and candidates after copied prompts or documents.
    section = re.split(r"(?im)^\s*(?:Passage|Question|Solution)\s*:", text, maxsplit=1)[
        0
    ]
    claims = {m.group(1).strip().strip("$") for m in ANSWER_CLAIM.finditer(section)}
    if len(claims) == 1:
        return next(iter(claims))
    first = section.strip().splitlines()
    if len(first) == 1 and len(first[0].split()) <= 12:
        return first[0].strip().strip(". $")
    return None


def score(row, ids, text, repetition):
    task = row["task"]
    if task == "continue":
        # Fixed 256-token budget. Compare clipped content-word overlap with the withheld train paragraph continuation.
        generated = [w for w in normalize(text) if len(w) > 3]
        target = [w for w in normalize(row["reference_tail"]) if len(w) > 3]
        overlap = sum((Counter(generated) & Counter(target)).values())
        grounding = 2 * overlap / max(1, len(generated) + len(target))
        return -repetition + 0.2 * grounding, False, False, repetition
    trimmed, mark = trim(text, ANSWER)
    pred = complete_answer(task, trimmed, mark.group(1).strip() if mark else None)
    # Scoring obeys the benchmark's official prediction; shaping never overrides it.
    candidate = statement(trimmed) if pred is None else None
    if task == "squad":
        correct, f1 = squad_score(row["gold"], pred)
        weak = 0.0
        if candidate and len(normalize(candidate)) <= 18:
            passage = " " + " ".join(normalize(row["context"])) + " "
            if " " + " ".join(normalize(candidate)) + " " in passage:
                exact, partial = squad_score(row["gold"], candidate)
                weak = 0.65 * exact + 0.20 * partial
        answer = 2.0 * correct + 0.65 * f1 + weak
    else:
        correct = grade_math(row["gold"], pred)
        weak = (
            0.55
            if candidate and len(candidate) <= 80 and grade_math(row["gold"], candidate)
            else 0.0
        )
        matches = intermediate(trimmed) & {
            tuple(v) for v in row["verified_intermediate"]
        }
        answer = 2.5 * correct + weak + 0.12 * min(2, len(matches))
    # Invalid early exits must not beat longer incorrect attempts merely by avoiding repetition.
    if answer <= 0 and len(normalize(trimmed)) < 4:
        answer -= 0.35
    # An empty answer or wrong answer tag earns no positive formatting reward.
    return (
        float(answer) - 0.20 * repetition,
        bool(correct),
        pred is not None,
        repetition,
    )


def group_penalties(task, batch, scale):
    """Return bounded anti-collapse costs and whether verified-answer supervision is needed."""
    if task == "continue":
        return [0.0] * len(batch), False
    canonical = []
    wrong = Counter()
    for _, result, text in batch:
        trimmed, mark = trim(text, ANSWER)
        pred = complete_answer(task, trimmed, mark.group(1).strip() if mark else None)
        key = re.sub(r"\s+", "", pred).strip(".$").casefold() if pred else None
        canonical.append(key)
        if key and not result[1]:
            wrong[key] += 1
    costs = []
    for key, (_, result, _) in zip(canonical, batch):
        if result[1]:
            cost = 0.0
        elif key is None:
            # No escape by replacing a collapsed wrong prediction with an empty answer marker.
            cost = scale
        else:
            cost = scale * (wrong[key] - 1) / max(len(batch) - 1, 1)
        costs.append(cost)
    no_correct = not any(item[1][1] for item in batch)
    failed = no_correct and (not wrong or len(wrong) == 1 and max(wrong.values()) >= 2)
    return costs, failed
