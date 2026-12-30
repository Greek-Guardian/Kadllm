"""Validate and identify a saved relay without loading either backbone."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def inspect(path):
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = {"bridge": load_file(str(path), device="cpu")}
    else:
        state = torch.load(path, weights_only=True, map_location="cpu")
    bridge = state["bridge"]
    if not bridge or any(not isinstance(v, torch.Tensor) for v in bridge.values()):
        raise ValueError("Expected named bridge tensors")
    stripped = {k.removeprefix("linear."): v for k, v in bridge.items()}
    if "U" in stripped:
        weight, right = stripped["U"], stripped["V"]
        if right.ndim != 2 or weight.ndim != 2 or weight.shape[1] != right.shape[0]:
            raise ValueError("Invalid low-rank factors")
    else:
        weight = stripped["weight"]
    if weight.ndim != 2 or stripped["bias"].shape != weight.shape[:1]:
        raise ValueError("Inconsistent affine bridge dimensions")
    config = state.get("config", state)
    return dict(
        step=state.get("step"),
        sha256=checksum,
        models=config.get("models"),
        cuts=config.get("cuts"),
        optimizer="optim" in state or "optimizer" in state,
        shapes={k: list(v.shape) for k, v in bridge.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--sha256", help="Expected digest from the experiment index")
    args = parser.parse_args()
    record = inspect(args.checkpoint)
    if args.sha256 and record["sha256"] != args.sha256.lower():
        parser.exit(1, "Checkpoint digest mismatch\n")
    print(json.dumps(record, indent=2))
