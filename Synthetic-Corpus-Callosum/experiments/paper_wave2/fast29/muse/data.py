"""Same six-source document split and interleave as large1218."""
import json
import random
from pathlib import Path
from aligned import Codec, Pieces

ROOT = Path("../formal")
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
SOURCES = json.loads(Path("../sources.json").read_text())

def windows(codec, name, split):
    pending = []
    for i in range(len(MANIFEST["sources"][name]["files"])):
        with (ROOT / f"{name}-{i}.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["split"] != split:
                    continue
                if codec.bos is not None:
                    pending.append(codec.bos)
                pending.extend(codec.t.encode(row["text"], add_special_tokens=False).ids)
                pending.append(codec.eos)
                stop = len(pending) // 512 * 512
                for pos in range(0, stop, 512):
                    yield pending[pos:pos+512]
                del pending[:stop]

def batches(cfg, split, rank, world, start):
    donor, reader = map(Codec, (cfg["donor"], cfg["reader"]))
    align = Pieces(donor, reader)
    order = [k for k, spec in SOURCES.items() for _ in range(spec["target"] // 10000)]
    assert len(order) == cfg["batch"] == 256
    random.Random(1402).shuffle(order)
    streams = {k: windows(reader, k, split) for k in SOURCES}
    for step in range(1 if split == "val" else cfg["steps"]):
        for idx, key in enumerate(order):
            try:
                ids = next(streams[key])
            except StopIteration as exc:
                raise RuntimeError(f"Corpus exhausted: {key}, {split}, step {step}") from exc
            if step >= start and idx % world == rank:
                tokens, ends, valid = align.plan(ids)
                assert ends[-1] == len(tokens) - 1
                yield dict(reader=ids, donor=tokens, ends=ends, valid=valid)
