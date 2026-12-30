import json, sys, torch
from torch.nn import functional as F
from mamba_pair import Pair

key = sys.argv[1]
native = Pair(key, False)
relay = Pair(key, True)
with torch.inference_mode(), open(key + "-diag.jsonl", "w", buffering=1) as dst:
    for idx, row in enumerate(json.load(open("inputs.json"))["articles"]):
        ids = native.bt.encode(row["prompt"], add_special_tokens=False)
        metrics = {}
        for label, pos in [
            ("last16", list(range(len(ids)))[-16:]),
            ("common", [i for i, t in enumerate(ids) if t not in relay.special][-16:]),
        ]:
            p = native.head(native.run(ids)[0][:, pos]).float().log_softmax(-1)
            q = relay.head(relay.run(ids)[0][:, pos]).float().log_softmax(-1)
            metrics[label] = [
                F.kl_div(q, p, log_target=True, reduction="sum").item() / len(pos),
                (p.argmax(-1) == q.argmax(-1)).float().mean().item(),
            ]
        dst.write(json.dumps(dict(index=idx, **metrics)) + "\n")
