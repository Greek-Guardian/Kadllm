"""Sentence grounding and atomic relation coverage, with a multilingual NLI judge."""

from pathlib import Path
import json, re, sqlite3, tarfile, sys
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

root = Path.cwd()
device = (
    "cuda"
    if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)
modelpath = sys.argv[1]
tok = AutoTokenizer.from_pretrained(modelpath)
net = AutoModelForSequenceClassification.from_pretrained(modelpath).eval().to(device)
assert net.config.id2label[0] == "entailment"
claims = {
    "EN": [
        "Mara counted seventeen loose tiles on the east ramp.",
        "The earlier count of seventy-one was withdrawn.",
        "The north steps stayed open.",
        "On Tuesday the blue ferry delivered rope and drinking water.",
        "The ferry carried no replacement tiles.",
        "No injury was reported on Tuesday.",
        "The lab confirmed standing water at the joints.",
        "The cause remained unknown.",
        "The repair quote was unapproved.",
        "Mara plans to compare photos and measure the gaps on Friday.",
        "There is no announced reopening date.",
    ],
    "ZH": [
        "林澈数出东侧坡道有十七块松动石板。",
        "初稿记载的七十一块已被更正。",
        "北侧台阶保持开放。",
        "周二蓝色渡船送来绳索和饮用水。",
        "渡船没有运来替换石板。",
        "周二没有受伤报告。",
        "实验室确认接缝有积水。",
        "原因尚未查明。",
        "维修报价没有获批。",
        "林澈计划在周五比对照片并测量缝隙。",
        "尚未公布重开日期。",
    ],
}
cache = sqlite3.connect(root / "paired-long-nli-cache.db")
cache.execute(
    "create table if not exists score (p text,h text,s text,primary key(p,h))"
)


def score(pairs):
    result = {}
    pairs = list(dict.fromkeys(pairs))
    for p, h in pairs:
        v = cache.execute("select s from score where p=? and h=?", (p, h)).fetchone()
        if v:
            result[p, h] = json.loads(v[0])
    pending = [u for u in pairs if u not in result]
    with torch.inference_mode():
        for i in range(0, len(pending), 12):
            group = pending[i : i + 12]
            ps, hs = zip(*group)
            inp = tok(
                list(ps),
                list(hs),
                padding=True,
                truncation=True,
                max_length=480,
                return_tensors="pt",
            ).to(device)
            vals = net(**inp).logits.float().softmax(-1).cpu().tolist()
            for pair, v in zip(group, vals):
                cache.execute(
                    "insert or replace into score values(?,?,?)", (*pair, json.dumps(v))
                )
                result[pair] = v
        cache.commit()
    return result


def judge(r):
    fragments = [
        s.strip()
        for s in re.split(r"(?<=[。！？.!?])\s*|\n+", r["text"])
        if len(s.strip()) >= 6 and not s.strip().endswith(("：", ":"))
    ]
    spans = []
    for s in fragments:
        ids = tok.encode(s, add_special_tokens=False)
        spans.extend(
            [s]
            if len(ids) <= 96
            else [tok.decode(ids[j : j + 96]) for j in range(0, len(ids), 96)]
        )
    spans = list(dict.fromkeys(spans))
    source = " ".join(r["records"])
    cs = claims[r["lang"]]
    findings = score([(source, s) for s in spans])
    ent = [s for s in spans if findings[source, s][0] >= 0.65]
    con = [s for s in spans if findings[source, s][2] >= 0.65]
    chunks = []
    chunk = ""
    n = 0
    for s in spans:
        k = len(tok.encode(s, add_special_tokens=False))
        if n + k > 255 and chunk:
            chunks.append(chunk)
            chunk = ""
            n = 0
        chunk += s + " "
        n += k
    if chunk:
        chunks.append(chunk)
    coverage = score([(p, c) for p in chunks for c in cs])
    hit = [c for c in cs if max((coverage[p, c][0] for p in chunks), default=0) >= 0.65]
    return dict(
        spans=len(spans),
        supported=len(ent),
        contradictions=len(con),
        covered=len(hit),
        hits=hit,
        flagged=con,
    )


if __name__ == "__main__":
    dst = root / "judgments.jsonl"
    done = (
        {json.loads(l)["key"] for l in dst.read_text().splitlines()}
        if dst.exists()
        else set()
    )
    with tarfile.open(root / "results.tgz") as t, dst.open("a", buffering=1) as out:
        for f in t.getnames():
            for line in t.extractfile(f):
                r = json.loads(line)
                k = f + "/" + r["id"]
                if r["type"] == "write" and k not in done:
                    out.write(
                        json.dumps(dict(key=k, **judge(r)), ensure_ascii=False) + "\n"
                    )
