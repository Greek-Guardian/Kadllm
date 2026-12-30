import csv, glob, json, collections, statistics
from pathlib import Path

d = Path("research/platos_key/grpo_h200/continuation")
rows = [
    r
    for p in glob.glob(
        ".data/platos_key/grpo_h200_512/results/evaluation512v2/llama-qwen-relay-*"
    )
    for l in open(p)
    for r in [json.loads(l)]
    if r["task"] == "math500"
]
ids = [
    428,
    175,
    461,
    407,
    80,
    88,
    256,
    241,
    68,
    180,
    295,
    211,
    8,
    389,
    104,
    292,
    9,
    308,
    173,
    337,
    400,
    370,
    280,
    92,
    471,
    224,
    417,
    219,
    297,
    238,
    31,
    253,
]
wrong = {175, 407, 80, 88, 292, 308, 92, 417, 238}
amb = {9, 280}


def label(r):
    i = r["index"]
    if i not in ids:
        return ""
    if i in wrong:
        return "explicit-wrong-step"
    if i in amb:
        return "ambiguous"
    if i == 428:
        return "unsupported-wrong-conclusion"
    return "incomplete-or-restatement"


with (d / "math512_audit.csv").open("w") as f:
    out = csv.writer(f)
    out.writerow(
        [
            "index",
            "prediction",
            "gold",
            "correct",
            "body_words",
            "sampled_manual_label",
            "question",
            "raw_output",
        ]
    )
    for r in sorted(rows, key=lambda x: x["index"]):
        if r["pred"] in ("1", "10", "12") or r["index"] in ids:
            body = r["output"].split("####")[0]
            out.writerow(
                [
                    r["index"],
                    r["pred"],
                    r["gold"],
                    r["correct"],
                    len(body.split()),
                    label(r),
                    r["question"],
                    r["output"],
                ]
            )
for tag, part in [
    (
        "modewrong",
        [r for r in rows if r["pred"] in ("1", "10", "12") and not r["correct"]],
    ),
    (
        "others",
        [
            r
            for r in rows
            if r["pred"] is not None
            and r["pred"] not in ("1", "10", "12")
            and not r["correct"]
        ],
    ),
]:
    print(
        tag,
        len(part),
        sum(len(r["output"].split("####")[0].split()) <= 12 for r in part),
        statistics.median(len(r["output"].split("####")[0].split()) for r in part),
        collections.Counter(label(r) for r in part if label(r)),
    )
