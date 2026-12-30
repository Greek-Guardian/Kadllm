"""Export exact prompts, dataset references and three rollout texts."""

import json
from pathlib import Path
from transformers import AutoTokenizer

CASES = (24, 25, 5, 3)


def main():
    tok = AutoTokenizer.from_pretrained("Qwen3-4B-Base")
    rows = [
        r
        for s in Path("diverse-relay-data.jsonl").read_text().splitlines()
        if (r := json.loads(s))["split"] == "test"
    ]
    methods = ("linear", "mlp", "transformer")
    outputs = {}
    for m in methods:
        outputs[m] = {
            r["index"]: r
            for l in Path(f"diverse-eval-{m}.log").read_text().splitlines()
            if l.startswith("RESULT ") and (r := json.loads(l[7:]))["stage"] == "eval"
        }
    body = []
    for i in CASES:
        row = rows[i]
        body.append(f"## {row['source']} / Case {i}\n")
        items = [
            ("前缀", tok.decode(row["ids"][:256])),
            ("原文后缀", tok.decode(row["ids"][256:384])),
        ]
        for m in methods:
            output = outputs[m][i]
            assert (output["source"], output["article_id"]) == (
                row["source"],
                row["id"],
            )
            items.append((m, output["text"]))
        for label, text in items:
            body.append(f"### {label}\n\n````text\n{text}\n````\n")
    Path("diverse-relay-cases.md").write_text("\n".join(body), encoding="utf-8")


if __name__ == "__main__":
    main()
