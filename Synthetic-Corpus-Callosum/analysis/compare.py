"""Recompute paired metrics from archived checkpoints' evaluation outputs."""

import csv, gzip, html, io, json, statistics as st, tarfile
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "evidence", type=Path, help="Unpacked step-46400 evidence directory"
)
d = parser.parse_args().evidence.resolve()
base = d / "long-reference"


def read(t, n):
    return [json.loads(l) for l in t.extractfile(n)]


def unique(rows, keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    assert len(result) == len(rows)
    return result


def write(name, head, rows):
    with (d / name).open("w", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([head, *rows])


with tarfile.open(d / "reference.tgz") as t:
    inp = json.load(t.extractfile("inputs.json"))
    blob = t.extractfile("results.tgz").read()
with (
    tarfile.open(fileobj=io.BytesIO(blob)) as old,
    tarfile.open(d / "results.tgz") as new,
):
    models = []
    diags = []
    for t, mode in [(old, "native"), (old, "relay"), (new, "relay")]:
        rows = [
            r
            for n in t.getnames()
            if n.startswith("llama-qwen-" + mode + "-")
            for r in read(t, n)
        ]
        a = unique(rows, ["task", "index"])
        assert set(a) == {(k, i) for k, l in inp.items() for i in range(len(l))}
        assert {r["step"] for r in rows} == {46400 if t is new else 10000}
        models.append(a)
    for t in [old, new]:
        a = read(t, "llama-qwen-diag.jsonl")
        assert {r["index"] for r in a} == set(range(120)) and len(a) == 120
        diags.append([st.mean(r["common"][i] for r in a) for i in (0, 1)])
bench = []
arts = []
page = [
    "<!doctype html><meta charset=utf-8><title>三路完整输出</title><style>body{max-width:1000px;margin:36px auto;font:16px/1.55 system-ui}pre{white-space:pre-wrap}summary{cursor:pointer}</style><h1>原生 Qwen、step 10000、step 46400 同题输出</h1>"
]


def show(title, prompt, texts):
    page.append(
        "<details><summary>"
        + html.escape(title)
        + "</summary><h3>输入</h3><pre>"
        + html.escape(prompt)
        + "</pre>"
    )
    for name, txt in zip(["原生 Qwen", "step 10000", "step 46400"], texts):
        page.append("<h3>" + name + "</h3><pre>" + html.escape(txt) + "</pre>")
    page.append("</details>")


for task, questions in inp.items():
    keys = [(task, i) for i in range(len(questions))]
    if task == "articles":
        for k in keys:
            paths = [a[k] for a in models]
            assert len({r["prompt"] for r in paths}) == 1
            show("续写 " + str(k[1]), paths[0]["prompt"], [r["output"] for r in paths])
        for n in (128, 256):

            def rep(tokens):
                assert len(tokens) == 256
                return 1 - len({tuple(tokens[i : i + 4]) for i in range(n - 3)}) / (
                    n - 3
                )

            arts.append(
                [n, *[st.mean(rep(m[k]["tokens"]) for k in keys) for m in models]]
            )
    else:
        assert all(
            all(m[k]["gold"] == models[0][k]["gold"] for k in keys) for m in models
        )
        counts = [sum(int(m[k]["correct"]) for k in keys) for m in models]
        bench.append(
            [
                task,
                len(keys),
                *counts,
                sum(
                    models[2][k]["correct"] and not models[1][k]["correct"]
                    for k in keys
                ),
                sum(
                    models[1][k]["correct"] and not models[2][k]["correct"]
                    for k in keys
                ),
            ]
        )
write(
    "八项同题.csv",
    ["任务", "题数", "原生", "10000", "46400", "由错转对", "由对转错"],
    bench,
)
records = json.load(gzip.open(d / "long-inputs.json.gz", "rt"))
ref = {r["id"]: r for r in records}
long = []
judges = []
for mode in ["native", "relay"]:
    arr = {}
    for name in ["short", "paired", "grouped"]:
        with tarfile.open(base / (name + ".tgz")) as t:
            for f in t.getnames():
                if not f.startswith("llama-qwen-" + mode) or not f.endswith(".jsonl"):
                    continue
                for r in read(t, f):
                    if r.get("id") in ref and (
                        r.get("prompt") == ref[r["id"]]["prompt"]
                        or r.get("type") == "read"
                    ):
                        arr[r["id"]] = r
    long.append(arr)
    js = [
        json.loads(l)
        for name in ["paired", "grouped"]
        for l in (base / (name + ".jsonl")).read_text().splitlines()
    ]
    judges.append(
        {
            r["key"].split("/")[-1]: r
            for r in js
            if r["key"].startswith("llama-qwen-" + mode + ".jsonl/")
        }
    )
with tarfile.open(d / "long-results.tgz") as t:
    a = [r for n in t.getnames() for r in read(t, n)]
    assert len(a) == len({r["id"] for r in a}) == 424
    long.append({r["id"]: r for r in a})
judges.append(
    {
        r["key"].split("/")[-1]: r
        for l in (d / "long-judgments.jsonl").read_text().splitlines()
        if (r := json.loads(l))
    }
)
reading = []
writing = []
for i, arr in enumerate(long):
    assert set(arr) == set(ref), (i, set(ref) - set(arr))
    for lang in ["EN", "ZH"]:
        ids = [k for k, r in ref.items() if r["type"] == "read" and r["lang"] == lang]
        assert len(ids) == 192 and all(arr[k]["gold"] == ref[k]["gold"] for k in ids)
        reading.append([i, lang, sum(arr[k]["correct"] for k in ids), len(ids)])
    js = judges[i]
    assert set(js) == {k for k, r in ref.items() if "records" in r}
    ids = list(js)
    writing.append(
        [
            i,
            len(ids),
            st.mean(arr[k]["tokens"] for k in ids),
            st.mean(arr[k]["rep"] for k in ids),
            st.mean(js[k]["covered"] for k in ids),
            sum(js[k]["supported"] for k in ids) / sum(js[k]["spans"] for k in ids),
            sum(
                arr[k]["tokens"] >= 512
                and arr[k]["rep"] <= 0.15
                and js[k]["covered"] >= 8
                and js[k]["supported"] / max(1, js[k]["spans"]) >= 0.70
                and js[k]["contradictions"] == 0
                for k in ids
            ),
        ]
    )
for k, r in ref.items():
    if r["type"] == "write":
        assert all(m[k]["prompt"] == r["prompt"] for m in long)
        show("长文 " + k, r["prompt"], [m[k]["text"] for m in long])
(d / "三路完整生成.html").write_text("\n".join(page))
res = dict(
    bench=bench, articles=arts, diagnostics=diags, reading=reading, writing=writing
)
(d / "summary.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res))
write(
    "长文条件.csv",
    [
        "条件",
        "路径",
        "生成token",
        "重复4gram",
        "事实覆盖/11",
        "获支持片段",
        "全部片段",
        "被判矛盾片段",
    ],
    [
        [
            k,
            m,
            arr[k]["tokens"],
            arr[k]["rep"],
            judges[i][k]["covered"],
            judges[i][k]["supported"],
            judges[i][k]["spans"],
            judges[i][k]["contradictions"],
        ]
        for k in judges[2]
        for i, (m, arr) in enumerate(zip(["原生", "10000", "46400"], long))
    ],
)
write(
    "逐篇续写.csv",
    ["编号", "语料", "长度", "原生重复率", "10000重复率", "46400重复率"],
    [
        [
            idx,
            inp["articles"][idx]["source"],
            n,
            *[
                1
                - len(set(zip(t[: n - 3], t[1 : n - 2], t[2 : n - 1], t[3:n])))
                / (n - 3)
                for a in models
                for t in [a["articles", idx]["tokens"]]
            ],
        ]
        for idx in range(120)
        for n in [128, 256]
    ],
)
# Resample paired articles to describe variability of the repetition-rate difference.
import random

rng = random.Random(811)
ar = list(csv.DictReader((d / "逐篇续写.csv").open(encoding="utf-8-sig")))
delta = [
    float(v["46400重复率"]) - float(v["10000重复率"]) for v in ar if v["长度"] == "256"
]
boots = sorted(st.mean(rng.choices(delta, k=len(delta))) for _ in range(5000))
res["paired_repetition"] = {
    "delta": st.mean(delta),
    "ci95": [boots[124], boots[4874]],
    "less": sum(z < 0 for z in delta),
    "same": sum(z == 0 for z in delta),
    "more": sum(z > 0 for z in delta),
}
(d / "summary.json").write_text(json.dumps(res, indent=2))
