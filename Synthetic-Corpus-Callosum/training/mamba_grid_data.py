import json
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen3-4B-Base")
n = Counter()
rows = []
for line in open("long-relay-data.jsonl"):
    r = json.loads(line)
    if r["split"] == "train" and n[r["source"]] < 12:
        n[r["source"]] += 1
        rows.append(
            dict(
                source=r["source"],
                sha=r["sha256"],
                text=tok.decode(r["ids"], clean_up_tokenization_spaces=False),
            )
        )
assert list(n.values()) == [12] * 6 and len({r["sha"] for r in rows}) == len(rows)
Path("single-pass-cases/mamba-grid.json").write_text(
    json.dumps(rows, ensure_ascii=False)
)
