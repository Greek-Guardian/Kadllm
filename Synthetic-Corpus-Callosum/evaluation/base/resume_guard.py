"""Bind a benchmark shard to its inputs before accepting previously written rows."""
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import torch


def digest(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def claim(output, files, arguments):
    lock = Path(str(output) + ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = Path(str(output) + ".manifest.json")
        text = json.dumps(dict(files={str(f): digest(f) for f in files},
                               args=arguments, torch=torch.__version__, python=sys.version),
                          sort_keys=True, indent=2)
        if manifest.exists():
            if manifest.read_text() != text:
                raise ValueError(f"Resume inputs changed for {output}. Use a fresh directory.")
        elif output.exists() and output.stat().st_size:
            raise ValueError(f"Unverified existing rows in {output}. Use a fresh directory.")
        else:
            tmp = manifest.with_suffix(".tmp")
            tmp.write_text(text)
            tmp.replace(manifest)
        return lock
    except BaseException:
        lock.close()
        raise
