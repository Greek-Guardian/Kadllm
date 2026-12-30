"""Publish shuffled, globally unique windows into fixed-size training files."""

import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np



def publish(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True))
    tmp.replace(path)


def next_chunk(inputs, state, quotas):
    # A fixed interleave also fixes which source owns a duplicate window.
    start, source = min((state[s][0], s) for s in quotas if state[s][1] < quotas[s])
    path = inputs / source / "ids.bin"
    if not path.exists():
        return None
    available = path.stat().st_size // 2048
    end = start + 4096
    if available < end:
        if not (path.parent / "READY.json").exists():
            return None
        available = path.stat().st_size // 2048
        if available <= start:
            raise RuntimeError(f"{source} exhausted before quota")
        end = min(end, available)
    return source, path, start, end


def main(pool, builder):
    from relay_single_pass_data import SOURCES
    inputs = Path("single-pass-v1") / pool
    root = inputs / "stream"
    root.mkdir(exist_ok=True)
    lock = (root / "publisher.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    quotas = {s: 160000 * cfg[2] for s, cfg in SOURCES.items()}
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
    if not (root / "READY.json").exists():
        publish(
            root / "READY.json", dict(pool=pool, quotas=quotas, run_id=uuid.uuid4().hex)
        )
    while any(state[s][1] < q for s, q in quotas.items()):
        chunk = next_chunk(inputs, state, quotas)
        if chunk is not None:
            s, file, start, end = chunk
            count, q = state[s][1], quotas[s]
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
                if digest not in seen:
                    seen.add(digest)
                    selected.append(i)
                    if count + len(selected) == q:
                        break
            outputs[s][count : count + len(selected)] = rows[selected]
            outputs[s].flush()
            state[s] = [end, count + len(selected)]
            publish(status, state)
        else:
            rc = Path.home() / ".cache/webshell/jobs" / builder / "done.rc"
            if rc.exists():
                raise RuntimeError(f"Corpus exhausted before quota: {state}")
            time.sleep(2)
    assert len(seen) == 2560000
    publish(root / "complete.json", state)


if __name__ == "__main__":
    main(*sys.argv[1:])
