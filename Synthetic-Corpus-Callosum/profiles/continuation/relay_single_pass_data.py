"""Build disjoint receiver windows and a frozen holdout manifest for one-pass relay training."""

import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import ahocorasick
import numpy as np
import pyarrow.parquet as pq
import requests
from transformers import AutoTokenizer

ROOT = Path("single-pass-v1")
# 16 equal slots per batch; same per-source weights as the original recipe.
SOURCES = {
    "enwiki": ("wikimedia/wikipedia", "20231101.en", 2),
    "zhwiki": ("wikimedia/wikipedia", "20231101.zh", 4),
    "news": ("vblagoje/cc_news", "plain_text", 2),
    "zhweb": ("Skywork/SkyPile-150B", "data", 4),
    "enweb": ("Skylion007/openwebtext", "plain_text", 3),
    "stories": ("roneneldan/TinyStories", "data", 1),
}


def norm(s):
    return re.sub(r"[^\w]+|_", "", unicodedata.normalize("NFKC", s).casefold())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from strings(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from strings(value)


def protect():
    tok = AutoTokenizer.from_pretrained("Qwen3-4B-Base")
    probes = set()
    hashes = set()

    def add(text):
        s = norm(text)
        if len(s) < 8:
            return
        # A copied 63-character passage contains at least one indexed 32-character probe.
        probes.update(s[i : i + 32] for i in range(0, max(len(s) - 31, 1), 32))
        probes.add(s[-32:])

    held = []
    for line in Path("long-relay-data.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["split"] in ("val", "test"):
            text = tok.decode(row["ids"], clean_up_tokenization_spaces=False)
            add(text)
            hashes.add(row["sha256"])
            held.append((row["split"], row["source"], row["sha256"]))
    val = {h for split, _, h in held if split == "val"}
    test = {h for split, _, h in held if split == "test"}
    assert len(val) == len(test) == 120 and val.isdisjoint(test)
    paths = [
        Path("relay-expanded-data") / n
        for n in (
            "arc.parquet",
            "gsm8k.jsonl",
            "hella.parquet",
            "lambada.parquet",
            "math500.jsonl",
            "squad.parquet",
            "svamp.jsonl",
            "wino.parquet",
        )
    ]
    assert len([p for p in paths if p.suffix in (".jsonl", ".parquet")]) == 8
    for path in paths:
        if path.suffix == ".parquet":
            rows = pq.read_table(path).to_pylist()
        elif path.suffix == ".jsonl":
            rows = [json.loads(l) for l in path.read_text().splitlines()]
        else:
            continue
        for row in rows:
            for key in (
                "text",
                "context",
                "question",
                "problem",
                "Body",
                "Question",
                "sentence",
                "ctx",
                "endings",
                "solution",
                "answer",
                "answers",
                "choices",
            ):
                for text in strings(row.get(key)):
                    if (
                        key
                        not in ("answer", "answers", "choices", "endings", "solution")
                        or len(norm(text)) >= 32
                    ):
                        add(text)
    for path in sorted(Path("single-pass-cases").glob("*")):
        if path.suffix == ".json":
            for s in strings(json.loads(path.read_text())):
                add(s)
        elif path.suffix == ".md":
            for s in path.read_text().splitlines():
                add(s)
    assert Path("single-pass-cases/base-chinese-case-results.json").exists()
    machine = ahocorasick.Automaton()
    for probe in probes:
        machine.add_word(probe, True)
    machine.make_automaton()
    return (
        machine,
        hashes,
        dict(
            heldout=held,
            probe_count=len(probes),
            probe_sha256=sha("\n".join(sorted(probes)).encode()),
        ),
    )


def shards(source):
    repo, folder, _ = SOURCES[source]
    api = f"https://huggingface.co/api/datasets/{repo}"
    revision = requests.get(api, timeout=60).json()["sha"]
    # SkyPile's original shards are plain JSONL. Prefer the parquet conversion for streaming.
    if source == "zhweb":
        revision = requests.get(
            api + "/revision/refs%2Fconvert%2Fparquet", timeout=60
        ).json()["sha"]
        folder = "default/partial-train"
    url = f"{api}/tree/{revision}/{folder}"
    files = []
    while url:
        r = requests.get(url, timeout=90)
        r.raise_for_status()
        files.extend(
            x
            for x in r.json()
            if x["path"].endswith(".parquet")
            and "valid" not in x["path"]
            and "test" not in x["path"]
        )
        url = r.links.get("next", {}).get("url")
    return repo, revision, sorted(files, key=lambda f: f["path"])


def download(url, local, size):
    # Read bounded byte ranges; each successful piece is validated before being written.
    block = 8 << 20
    with local.open("wb") as handle:
        handle.truncate(size)

        def piece(start):
            stop = min(start + block, size) - 1
            for attempt in range(6):
                try:
                    response = requests.get(
                        f"{url}?range={start}-{stop}&attempt={attempt}",
                        headers={"Range": f"bytes={start}-{stop}"},
                        timeout=(25, 120),
                        stream=True,
                    )
                    with response:
                        response.raise_for_status()
                        assert (
                            response.headers.get("Content-Range", "").lower()
                            == f"bytes {start}-{stop}/{size}"
                        )
                        data = response.content
                        assert len(data) == stop - start + 1
                        assert os.pwrite(handle.fileno(), data, start) == len(data)
                    return
                except (requests.RequestException, AssertionError):
                    if attempt == 5:
                        raise

        with ThreadPoolExecutor(10) as workers:
            list(workers.map(piece, range(0, size, block)))


def build(args):
    source, receiver = args
    target = SOURCES[source][2] * 800000
    path = ROOT / receiver / source
    path.mkdir(parents=True, exist_ok=True)
    if (path / "READY.json").exists():
        return
    bt = AutoTokenizer.from_pretrained(Path("cross-family-assets") / receiver)
    donor = "Llama-3.2-3B" if receiver != "Llama-3.2-3B" else "SmolLM3-3B-Base"
    from common_endpoints import Alignment

    aln = Alignment(
        AutoTokenizer.from_pretrained(Path("cross-family-assets") / donor), bt
    )
    machine, hold, manifest = PROTECTED
    repo, rev, files = shards(source)
    parent = json.loads(
        (Path("..") / ROOT / receiver / source / "READY.json").read_text()
    )
    files = [
        dict(f, repo=repo, rev=rev)
        for f in files
        if f["path"] not in set(parent["files"])
    ]
    chinese = source.startswith("zh")
    fallback = "HuggingFaceFW/fineweb-2" if chinese else "HuggingFaceFW/fineweb-edu"
    folder = "data/cmn_Hani/train" if chinese else "sample/100BT"
    api = "https://huggingface.co/api/datasets/" + fallback
    revision = requests.get(api, timeout=60).json()["sha"]
    extra = requests.get(api + "/tree/" + revision + "/" + folder, timeout=60).json()
    domains = [d for d in SOURCES if d.startswith("zh") == chinese]
    for f in sorted(
        (f for f in extra if f["path"].endswith(".parquet")), key=lambda f: f["path"]
    )[domains.index(source) :: len(domains)]:
        files.append(dict(f, repo=fallback, rev=revision))
    used_docs = set()
    used_windows = set()
    carry = []
    count = Counter()
    used_files = []
    # Oversupply for inter-domain duplicate removal.
    goal = target + max(2048, target // 50)
    with (path / "ids.bin").open("wb") as out:
        for item in files:
            repo, rev = item["repo"], item["rev"]
            local = path / "input.parquet"
            url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{item['path']}"
            download(url, local, item["size"])
            assert local.stat().st_size == item["size"]
            pf = pq.ParquetFile(local)
            used_files.append([repo, rev, item["path"]])
            for batch in pf.iter_batches(columns=["text"], batch_size=128):
                texts = []
                for text in batch.column(0).to_pylist():
                    if not text:
                        continue
                    text = text.strip()
                    s = norm(text)
                    digest = hashlib.sha256(s.encode()).digest()
                    if len(s) < 48 or digest in used_docs:
                        continue
                    if (
                        sha(text.encode()) in hold
                        or next(machine.iter(s), None) is not None
                    ):
                        count["excluded_docs"] += 1
                        continue
                    used_docs.add(digest)
                    texts.append(text)
                if not texts:
                    continue
                for ids in bt(texts, add_special_tokens=False, verbose=False)[
                    "input_ids"
                ]:
                    carry.extend(ids)
                    carry.append(bt.eos_token_id)
                end = len(carry) // 512 * 512
                for j in range(0, end, 512):
                    ids = carry[j : j + 512]
                    if any(i not in aln.bbytes and i != bt.eos_token_id for i in ids):
                        continue
                    # Verify canonical receiver encoding at each cut. Final stable positions are checked online.
                    valid = True
                    shared = 0
                    for part in aln.parts(ids):
                        if not part:
                            continue
                        data = b"".join(aln.bbytes[i] for i in part)
                        try:
                            text = data.decode()
                        except UnicodeDecodeError:
                            valid = False
                            break
                        if (
                            bt.encode(text, add_special_tokens=False, verbose=False)
                            != part
                        ):
                            valid = False
                            break
                        if aln.identical:
                            shared += len(part)
                        elif shared < 16:
                            aa = aln.a.encode(text, add_special_tokens=False)
                            ends = np.cumsum([len(aln.abytes[i]) for i in aa])
                            offsets = dict(zip(ends, range(1, len(aa) + 1)))
                            # Most byte ends are common. Confirm only as many as needed for admission.
                            pos = 0
                            for i in part:
                                pos += len(aln.bbytes[i])
                                if (
                                    pos in offsets
                                    and aln.encode_prefix(data[:pos])
                                    == aa[: offsets[pos]]
                                ):
                                    shared += 1
                                    if shared >= 16:
                                        break
                    if not valid or shared < 16:
                        continue
                    raw = np.asarray(ids, dtype="<i4").tobytes()
                    key = hashlib.sha256(raw).digest()
                    if key in used_windows:
                        continue
                    used_windows.add(key)
                    out.write(raw)
                    if len(used_windows) == goal:
                        break
                carry = carry[end:]
                if len(used_windows) == goal:
                    break
            local.unlink()
            print(source, len(used_windows), goal, flush=True)
            if len(used_windows) == goal:
                break
    assert len(used_windows) >= target, (source, len(used_windows), target)
    (path / "READY.json").write_text(
        json.dumps(
            dict(
                source=source,
                revision=rev,
                repo=repo,
                files=used_files,
                windows=len(used_windows),
                target=target,
                counts=count,
                **manifest,
            )
        )
    )


def main(receiver):
    global PROTECTED
    PROTECTED = protect()
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(build, [(s, receiver) for s in SOURCES]))
    seen = set()
    manifest = {}
    for source in SOURCES:
        p = ROOT / receiver / source
        meta = json.loads((p / "READY.json").read_text())
        ids = np.memmap(p / "ids.bin", dtype="<i4", mode="r").reshape(-1, 512)
        selected = []
        for i, row in enumerate(ids):
            key = hashlib.sha256(row.tobytes()).digest()
            if key in seen:
                continue
            seen.add(key)
            selected.append(i)
            if len(selected) == meta["target"]:
                break
        assert len(selected) == meta["target"]
        np.random.default_rng(811).shuffle(selected)
        np.save(p / "order.npy", np.array(selected, dtype=np.int32))
        manifest[source] = dict(
            count=len(selected),
            order_sha256=sha((p / "order.npy").read_bytes()),
            probe_sha256=meta["probe_sha256"],
        )
    assert (
        len(seen) == 12_800_000
        and len({v["probe_sha256"] for v in manifest.values()}) == 1
    )
    tmp = ROOT / receiver / "READY.tmp"
    tmp.write_text(json.dumps(manifest))
    tmp.replace(tmp.with_suffix(".json"))


if __name__ == "__main__":
    main(sys.argv[1])
