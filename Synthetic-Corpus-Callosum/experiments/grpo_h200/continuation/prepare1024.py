"""Build one-pass phase-512 data with explicit overlap checks against benchmark and pilot."""

from collections import Counter, defaultdict
import argparse
import gzip
import json
import random
from pathlib import Path
from prepare import norm, sig
from grounded_reward import intermediate
from scoring import complete_answer


class Holdout:
    def __init__(self):
        self.words = []
        self.exact = set()
        self.index = defaultdict(list)

    def add(self, text):
        words = norm(text).split()
        if not words:
            return
        digest = sig(text)
        if digest in self.exact:
            return
        self.exact.add(digest)
        keys = {tuple(words[i : i + 5]) for i in range(len(words) - 4)}
        n = len(self.words)
        self.words.append(keys)
        for key in keys:
            self.index[key].append(n)

    def matches(self, text):
        if sig(text) in self.exact:
            return True
        words = norm(text).split()
        keys = {tuple(words[i : i + 5]) for i in range(len(words) - 4)}
        counts = Counter(n for k in keys for n in self.index.get(k, ()))
        return any(
            m >= 3 and m >= 0.8 * min(len(keys), len(self.words[n]))
            for n, m in counts.items()
        )


def main():
    p = argparse.ArgumentParser()
    for field in ("downloads", "evaluation", "pilot_ids", "output"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    frozen = json.loads(args.evaluation.read_text())
    qs, passages = Holdout(), Holdout()
    for name in ("squad", "math500", "gsm8k", "svamp"):
        for r in frozen[name]:
            qs.add(r[1])
            if r[-1]:
                passages.add(r[-1])
    for name in ("arc", "hella", "wino", "lambada"):
        for choices, _ in frozen[name]:
            for ctx, cont in choices:
                qs.add(ctx.removeprefix("Question: ").removesuffix("\nAnswer:"))
                qs.add(ctx + cont)
    for r in frozen["articles"]:
        passages.add(r["prompt"])
    used = set(args.pilot_ids.read_text().splitlines())
    counts = Counter()
    rows = defaultdict(list)
    context_seen = set()
    opening_seen = set()
    math_prefix = frozen["math500"][0][3].rsplit("Question:", 1)[0]
    squad_prefix = frozen["squad"][0][3].split("Passage:", 1)[0]
    for path in sorted(args.downloads.glob("[ms]*-*-*.json")):
        for rr in json.loads(path.read_text())["rows"]:
            r = rr["row"]
            q = r.get("problem", r.get("question"))
            c = r.get("context", "")
            if sig(q) in used or qs.matches(q) or (c and passages.matches(c)):
                counts["excluded"] += 1
                continue
            used.add(sig(q))
            if c:
                words = c.split()
                if (
                    len(words) >= 70
                    and sig(c) not in used
                    and sig(c) not in context_seen
                ):
                    opening = " ".join(words[:32])
                    if sig(opening) not in opening_seen and not passages.matches(
                        opening
                    ):
                        rows["continue"].append(
                            dict(
                                task="continue",
                                prompt=opening,
                                id=sig(c),
                                gold=None,
                                reference_tail=" ".join(words[32:240]),
                            )
                        )
                        opening_seen.add(sig(opening))
                    context_seen.add(sig(c))
                prompt = squad_prefix + f"Passage: {c}\nQuestion: {q}\nSolution:"
                rows["squad"].append(
                    dict(
                        task="squad",
                        gold=r["answers"]["text"],
                        context=c,
                        id=sig(q),
                        prompt=prompt,
                    )
                )
            else:
                gold = complete_answer("math500", r["solution"], None)
                if gold:
                    rows["math500"].append(
                        dict(
                            task="math500",
                            id=sig(q),
                            gold=gold,
                            reference_work=r["solution"],
                            verified_intermediate=sorted(
                                intermediate(r["solution"], reference=True)
                            ),
                            prompt=math_prefix + f"Question: {q}\nSolution:",
                        )
                    )
    rng = random.Random(9882)
    with gzip.open(args.output, "wt") as out:
        for name, limit in [("squad", 1850), ("math500", 1900), ("continue", 1150)]:
            rng.shuffle(rows[name])
            print(
                name,
                "available",
                len(rows[name]),
                "export",
                min(limit, len(rows[name])),
                flush=True,
            )
            assert (
                len(rows[name])
                >= dict(squad=1590, math500=1590, **{"continue": 1024})[name]
            )
            for row in rows[name][:limit]:
                out.write(json.dumps(row) + "\n")
    print(dict(counts))


if __name__ == "__main__":
    main()
