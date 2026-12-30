"""Replay fixed writing and reading inputs on either direction of the Mamba/Pythia pair."""

import gzip, json, sys
from pathlib import Path
import torch
from mamba_pair import Pair

key, mode = sys.argv[1:]
pair = Pair(key, mode == "relay")
bt = pair.bt
valid = pair.invalid.clone()
for t in bt.all_special_ids:
    if t != bt.eos_token_id:
        valid[t] = True


@torch.inference_mode()
def run(row):
    ids = bt.encode(row["prompt"], add_special_tokens=False)
    h, cache = pair.run(ids, cached=row["type"] == "write")
    r = {**row, "input_tokens": len(ids)}
    if row["type"] == "read":
        labels = [bt.encode(" " + c, add_special_tokens=False) for c in "ABCD"]
        assert all(len(x) == 1 for x in labels)
        pred = int(pair.head(h[:, -1]).float()[0, [x[0] for x in labels]].argmax())
        r.update(pred=pred, correct=pred == row["gold"])
        r.pop("prompt")
    else:
        g = torch.Generator(device="cuda").manual_seed(row.get("seed", 811))
        out = []
        stop = "limit"
        temp = row["temp"]
        for i in range(1024):
            logits = pair.head(h[:, -1]).float()[0].masked_fill(valid, -torch.inf)
            if temp:
                v, ix = torch.sort(logits / temp, descending=True)
                p = v.softmax(0)
                p.masked_fill_(p.cumsum(0) - p >= 0.95, 0)
                tok = int(ix[torch.multinomial(p, 1, generator=g)])
            else:
                tok = int(logits.argmax())
            if tok == bt.eos_token_id:
                stop = "eos"
                break
            out.append(tok)
            if i < 1023:
                h, cache = pair.run([tok], cache, cached=True)
        grams = list(zip(out, out[1:], out[2:], out[3:]))
        r.update(
            text=bt.decode(out),
            tokens=len(out),
            rep=1 - len(set(grams)) / len(grams) if grams else 0,
            stop=stop,
        )
    return r


dst = Path(f"long-{key}-{mode}.jsonl")
seen = (
    {json.loads(l)["id"] for l in dst.read_text().splitlines()}
    if dst.exists()
    else set()
)
with dst.open("a", buffering=1) as f:
    for row in json.load(gzip.open("long-inputs.json.gz", "rt")):
        if row["id"] not in seen:
            f.write(json.dumps(run(row), ensure_ascii=False) + "\n")
