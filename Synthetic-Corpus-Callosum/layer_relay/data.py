"""Replay the paper's pinned data recipes, or normalize a local JSONL fixture."""

import argparse
import base64
from contextlib import contextmanager
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import random
import re
import shutil
import tempfile
import unicodedata
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data"
PAIRS = {
    "shared": ("qwen4", "qwen27"),
    "g30-32": ("gemma", "qwen27"),
    "Q32-30": ("qwen27", "gemma"),
}


def manifest(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf8"))


def check(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch for {path.name}: {h.hexdigest()}")


@contextmanager
def build(out):
    """Publish only complete, checked directories."""
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        yield stage
        stage.rename(out)


def selection(info):
    raw = zlib.decompress(base64.b64decode(info["include_bits"], validate=True))
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    n = info["rows"]
    if len(raw) != (n + 7) // 8 or bits[n:].any() or bits.sum() != info["selected"]:
        raise ValueError("Invalid inclusion mask")
    return bits[:n]


def selected(rows, info):
    for keep, row in zip(selection(info), rows, strict=True):
        if keep:
            yield row


def write(f, row):
    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def training_row(obj):
    row = {"ids": obj["ids"]}
    if "boundary" in obj:
        boundary = obj["boundary"]
        if type(boundary) is not int or not 0 <= boundary < len(row["ids"]) - 1:
            raise ValueError("boundary must index the last prompt ID before an answer")
        row["boundary"] = boundary
    return row


def local(src, out):
    count = 0
    with (
        src.open(encoding="utf8") as rows,
        (out / "train.jsonl").open("w", encoding="utf8") as dst,
    ):
        for line in rows:
            obj = json.loads(line)
            if not isinstance(obj, dict) or ("ids" in obj) == ("text" in obj):
                raise ValueError("Expected exactly one of text and ids")
            if "valid" in obj:
                raise ValueError("Use the plan reader to preserve valid masks")
            if "boundary" in obj and "ids" not in obj:
                raise ValueError("boundary requires reader IDs")
            if "ids" in obj:
                ids = obj["ids"]
                if (
                    not isinstance(ids, list)
                    or not ids
                    or any(type(i) is not int or i < 0 for i in ids)
                ):
                    raise ValueError("Invalid reader IDs")
                write(dst, training_row(obj))
            else:
                if not isinstance(obj["text"], str) or not obj["text"].strip():
                    raise ValueError("Invalid text")
                write(dst, {"text": obj["text"]})
            count += 1
    if not count:
        raise ValueError("Empty input")


def download(m, out):
    from huggingface_hub import hf_hub_download

    for key, source in m["sources"].items():
        for i, name in enumerate(source["files"]):
            path = hf_hub_download(
                repo_id=source["repo"],
                repo_type="dataset",
                revision=source["revision"],
                filename=name,
            )
            dest = out / f"{key}-{i}.parquet"
            shutil.copyfile(path, dest)
            check(dest, m["selection"][dest.stem + ".jsonl"]["raw_sha256"])


def clean_row(text):
    text = text.strip()
    norm = re.sub(r"[^\w]+|_", "", unicodedata.normalize("NFKC", text).casefold())
    h = hashlib.sha256(norm.encode()).hexdigest()
    return dict(
        text=text, hash=h, split="val" if int(h[:8], 16) % 500 == 0 else "train"
    )


def clean(m, src, out):
    import pyarrow.parquet as pq

    for name, info in m["selection"].items():
        raw = src / Path(name).with_suffix(".parquet")
        check(raw, info["raw_sha256"])
        batches = pq.ParquetFile(raw).iter_batches(
            columns=["text"], batch_size=128, use_threads=False
        )
        rows = (text for batch in batches for text in batch.column(0).to_pylist())
        with (out / name).open("w", encoding="utf8", newline="\n") as f:
            for text in selected(rows, info):
                print(json.dumps(clean_row(text), ensure_ascii=False), file=f)
        check(out / name, m["hashes"][name])


# Pinned historical plan format for the two cross-vocabulary directions.
def inverse():
    b = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    m = [i for i in range(256) if i not in b]
    return dict(zip(map(chr, b + list(range(256, 256 + len(m)))), b + m))


class Codec:
    def __init__(self, path, *, muse=False):
        from tokenizers import Tokenizer

        p = Path(path) / "tokenizer.json"
        self.t = Tokenizer.from_file(str(p))
        spec = json.loads(p.read_text())
        self.gemma = spec["decoder"]["type"] == "Sequence"
        self.special = {
            x["id"]: x["content"] for x in spec["added_tokens"] if x["special"]
        }
        self.bos = 2 if self.gemma else None
        self.eos = 1 if self.gemma else self.t.token_to_id("<|endoftext|>")
        if muse:
            self.bos, self.eos = 200000, 200001
            if (
                self.gemma
                or self.bos not in self.special
                or self.eos not in self.special
            ):
                raise ValueError("Muse special tokens changed")
        inv = inverse()
        if self.gemma:
            self.byte = [self.t.token_to_id("<0x%02X>" % i) for i in range(256)]
        else:
            self.byte = [self.t.token_to_id(c) for c in sorted(inv, key=inv.get)]
        if len(set(self.byte)) != 256 or None in self.byte:
            raise ValueError("Incomplete byte fallback")
        self.inv = inv

    def raw(self, i):
        s = self.t.id_to_token(i)
        if i in self.special:
            return self.special[i].encode()
        if self.gemma:
            if re.fullmatch(r"<0x[0-9A-F]{2}>", s):
                return bytes([int(s[3:5], 16)])
            return s.replace("▁", " ").encode()
        return bytes(self.inv[c] for c in s)

    def encode(self, b):
        try:
            a = self.t.encode(b.decode("utf8"), add_special_tokens=False).ids
            if a and b"".join(map(self.raw, a)) == b:
                return a
        except UnicodeDecodeError:
            pass
        return [self.byte[v] for v in b]


class Pieces:
    def __init__(self, donor, reader):
        self.a, self.b = donor, reader

    @lru_cache(maxsize=300000)
    def part(self, i):
        if i == self.b.eos:
            return (self.a.eos,)
        b = self.b.raw(i)
        ids = self.a.encode(b)
        if not ids or b"".join(map(self.a.raw, ids)) != b:
            raise ValueError("Non-invertible donor piece")
        return tuple(ids)

    def plan(self, tokens):
        ids = [] if self.a.bos is None else [self.a.bos]
        ends = []
        valid = []
        for j, i in enumerate(tokens):
            ids.extend(self.part(i))
            ends.append(len(ids) - 1)
            if i not in self.b.special:
                valid.append(j)
        if not valid:
            raise ValueError("No valid reader positions")
        return ids, ends, valid


def windows(texts, donor, reader, shared, size=512):
    buf = []
    for text in texts:
        ids = reader.t.encode(text, add_special_tokens=False).ids
        if shared and (
            not ids
            or max(ids) >= 248044
            or ids != donor.t.encode(text, add_special_tokens=False).ids
        ):
            continue
        if reader.bos is not None:
            buf.append(reader.bos)
        buf.extend(ids)
        buf.append(reader.eos)
        start = 0
        while len(buf) - start >= size:
            yield buf[start : start + size]
            start += size
        del buf[:start]


def texts(src, key, files, split):
    for i in range(len(files)):
        with (src / f"{key}-{i}.jsonl").open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                if row["split"] == split:
                    yield row["text"]


def pack(m, src, out, pair, donor, reader):
    for name, digest in m["hashes"].items():
        check(src / name, digest)
    shared = pair == "shared"
    align = Pieces(donor, reader)
    order = [
        key for key, s in m["sources"].items() for _ in range(s["target"] // 10000)
    ]
    if len(order) != 256:
        raise ValueError("Invalid recipe quotas")
    random.Random(1402).shuffle(order)
    for split, steps in [("val", 2 if shared else 1), ("train", 10000)]:
        streams = {
            k: windows(texts(src, k, s["files"], split), donor, reader, shared)
            for k, s in m["sources"].items()
        }
        path = out / (f"{split}.bin" if shared else f"{pair}.{split}")
        with (
            path.open("wb") as f,
            (out / f"{split}.jsonl").open("w", encoding="utf8") as dst,
        ):
            for _ in range(steps):
                for key in order:
                    ids = next(streams[key], None)
                    if ids is None:
                        raise ValueError(f"Insufficient {key} documents for {split}")
                    write(dst, {"ids": ids})
                    if shared:
                        f.write(np.asarray(ids, dtype="<u4").tobytes())
                    else:
                        a, e, v = align.plan(ids)
                        obj = dict(reader=ids, donor=a, ends=e, valid=v)
                        f.write(
                            (json.dumps(obj, separators=(",", ":")) + "\n").encode()
                        )
        check(path, m["shared_u32le"][split] if shared else m["plans"][path.name])


def response_mask():
    rng = np.random.default_rng(2601)
    mask = np.zeros((1000, 256), dtype=bool)
    for i, row in enumerate(mask):
        row[rng.choice(256, 25 + (i % 5 < 3), replace=False)] = True
    return mask


def trajectory(raw, donor, reader):
    user, assistant = raw["messages"][:2]
    if (user["role"], assistant["role"]) != ("user", "assistant"):
        raise ValueError("Unexpected chat roles")
    s, answer = user["content"], assistant["content"]
    rendered = f"<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def encode(tok):
        chat = tok.encode(rendered, add_special_tokens=False)
        ans = tok.encode(answer, add_special_tokens=False)[: 512 - len(chat)]
        return chat, ans

    chat, ans = encode(reader)
    if (
        (chat, ans) != encode(donor)
        or len(chat) > 448
        or len(ans) < 8
        or max(ans) >= 248044
    ):
        raise ValueError("Unsupported response trajectory")
    if chat[-4:] != [248068, 271, 248069, 271]:
        raise ValueError("Unexpected template")
    # Historical checksum used a literal four-character separator.
    digest = hashlib.sha256((s + r"\x00" + answer).encode()).hexdigest()
    return dict(uid=raw["uid"], ids=chat + ans, boundary=len(chat) - 1, sha=digest)


def response(m, src, binary, out, donor, reader):
    r = manifest("response")
    check(binary, m["shared_u32le"]["train"])
    mask = response_mask()
    np.save(out / "mask.npy", mask)
    check(out / "mask.npy", r["mask"])
    prefixes = out / "prefixes.jsonl"
    total = 0
    with prefixes.open("w", encoding="utf8", newline="\n") as f:
        for name, info in r["files"].items():
            path = src / name
            check(path, info["raw_sha256"])
            with path.open(encoding="utf8") as rows:
                for line in selected(rows, info):
                    tr = trajectory(json.loads(line), donor, reader)
                    total += len(tr["ids"]) - tr["boundary"] - 1
                    print(json.dumps(tr), file=f)
    check(prefixes, r["prefixes"])
    if total != r["answer_positions"] or mask.sum() != r["count"]:
        raise ValueError("Trajectory counts changed")
    base = np.memmap(binary, dtype="<u4", mode="r").reshape(-1, 512)
    with (
        prefixes.open(encoding="utf8") as answers,
        (out / "train.jsonl").open("w") as dst,
    ):
        for i, use_answer in enumerate(mask.flat):
            row = json.loads(next(answers)) if use_answer else {"ids": base[i].tolist()}
            write(dst, training_row(row))
        if answers.readline():
            raise ValueError("Unused trajectories")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("local", "download", "clean", "pack", "response"):
        p = commands.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        if name != "download":
            p.add_argument("--src", type=Path, required=True)
        if name in ("pack", "response"):
            p.add_argument("--donor", type=Path, required=True)
            p.add_argument("--reader", type=Path, required=True)
        if name == "pack":
            p.add_argument("--pair", choices=PAIRS, required=True)
        if name == "response":
            p.add_argument("--base", type=Path, required=True)
    args = parser.parse_args(argv)
    with build(args.out) as out:
        if args.command == "local":
            return local(args.src, out)
        m = manifest("six_sources")
        if args.command == "download":
            return download(m, out)
        if args.command == "clean":
            return clean(m, args.src, out)
        pair = getattr(args, "pair", "shared")
        for path, model in zip((args.donor, args.reader), PAIRS[pair]):
            check(path / "tokenizer.json", m["tokenizers"][model])
        if args.command == "pack":
            pack(m, args.src, out, pair, Codec(args.donor), Codec(args.reader))
        else:
            from transformers import AutoTokenizer

            donor, reader = [
                AutoTokenizer.from_pretrained(p, local_files_only=True)
                for p in (args.donor, args.reader)
            ]
            response(m, args.src, args.base, out, donor, reader)


if __name__ == "__main__":
    main()
