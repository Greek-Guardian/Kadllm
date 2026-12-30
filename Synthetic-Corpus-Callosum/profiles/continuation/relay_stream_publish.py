"""Publish shuffled, globally unique windows into fixed-size training files."""

import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np
from relay_single_pass_data import SOURCES


def publish(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True))
    tmp.replace(path)


def main(pool, builder):
    inputs = Path("single-pass-v1") / pool
    root = inputs / "stream"
    root.mkdir(exist_ok=True)
    lock = (root / "publisher.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    quotas = {s: 800000 * cfg[2] for s, cfg in SOURCES.items()}
    status = root / "counts.json"
    state = (
        json.loads(status.read_text())
        if status.exists()
        else {s: [0, 0] for s in quotas}
    )
    seen = set()
    outputs = {}
    for s, n in quotas.items():
        file = root / (s + ".bin")
        if not file.exists():
            with file.open("xb") as f:
                f.truncate(n * 2048)
        outputs[s] = np.memmap(file, dtype="<i4", mode="r+", shape=(n, 512))
        for row in outputs[s][: state[s][1]]:
            seen.add(hashlib.sha256(row).digest())
    assert len(seen) == sum(x[1] for x in state.values())
    prior = set()
    for f in (Path("../single-pass-v1") / pool / "stream").glob("*.bin"):
        prior.update(
            hashlib.sha256(r).digest()
            for r in np.memmap(f, dtype="<i4", mode="r").reshape(-1, 512)
        )
    assert len(prior) == 2560000
    if not (root / "READY.json").exists():
        publish(
            root / "READY.json", dict(pool=pool, quotas=quotas, run_id=uuid.uuid4().hex)
        )
    while any(state[s][1] < q for s, q in quotas.items()):
        progressed = False
        for s, q in quotas.items():
            start, count = state[s]
            file = inputs / s / "ids.bin"
            if count == q or not file.exists():
                continue
            end = min(start + 4096, file.stat().st_size // 2048)
            if end <= start:
                continue
            rows = np.memmap(
                file,
                dtype="<i4",
                mode="r",
                offset=start * 2048,
                shape=(end - start, 512),
            )
            perm = np.random.default_rng(811 + start).permutation(len(rows))
            selected = []
            for i in perm:
                digest = hashlib.sha256(rows[i]).digest()
                if digest not in seen and digest not in prior:
                    seen.add(digest)
                    selected.append(i)
                    if count + len(selected) == q:
                        break
            outputs[s][count : count + len(selected)] = rows[selected]
            outputs[s].flush()
            state[s] = [end, count + len(selected)]
            publish(status, state)
            progressed = True
        if not progressed:
            rc = Path.home() / ".cache/webshell/jobs" / builder / "done.rc"
            if rc.exists():
                raise RuntimeError(f"Corpus exhausted before quota: {state}")
            time.sleep(2)
    assert len(seen) == 12800000
    publish(root / "complete.json", state)


if __name__ == "__main__":
    main(*sys.argv[1:])
