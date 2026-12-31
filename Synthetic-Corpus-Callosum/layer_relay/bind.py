"""Bind a verified historical text bridge to two immutable local model snapshots."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from .data import manifest
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from .alignment import load_aligner
from .architectures import load_model, text_config
from .artifacts import binding, digest, make_bridge, save_bridge


class SeparateBias(torch.nn.Sequential):
    """The historical UV kernel adds the bias after its two FP32 matrix products."""

    def forward(self, x):
        return (x @ self[0].weight.T) @ self[1].weight.T + self[1].bias


def verify_snapshot(root, expected):
    """Reject a different revision even if all tensor shapes match."""
    names = {p.name for p in root.glob("*.safetensors")}
    if names != {k for k in expected if k.endswith(".safetensors")}:
        raise ValueError("Unexpected model shards")
    if (root / "adapter_config.json").exists() or (
        (root / "generation_config.json").exists()
        != ("generation_config.json" in expected)
    ):
        raise ValueError("Unexpected model configuration")

    def verify(name):
        if digest(root / name) != expected[name]:
            raise ValueError(f"Historical backbone mismatch: {name}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(verify, expected))


def paper_weights(path, expected):
    if digest(path) != expected:
        raise ValueError("Historical source SHA-256 mismatch")
    if path.suffix == ".safetensors":
        registry = Path(__file__).resolve().parents[1] / "registry" / "bridges.json"
        entries = json.loads(registry.read_text(encoding="utf8"))
        matches = [e for e in entries.values() if e["sha256"] == expected]
        if len(matches) != 1:
            raise ValueError("Expected a registered checkpoint")
        spec = matches[0]
        if "27B" not in spec["pair"]:
            raise ValueError("Use the original adapter for this legacy pair")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            if (f.metadata() or {}).get("source_sha256") != spec["source_sha256"]:
                raise ValueError("Source identity mismatch")
            state = {k: f.get_tensor(k) for k in f.keys()}
        cuts = spec["blocks"]
    elif path.suffix == ".pt":
        # Only use a trusted local training checkpoint with an independently verified hash.
        saved = torch.load(path, map_location="cpu", weights_only=True)
        cfg, state = saved["config"], saved["bridge"]
        cuts = [cfg["i"], cfg["j"]]
    else:
        raise ValueError("Expected .safetensors or a trusted local .pt")
    if len(cuts) != 2 or any(type(c) is not int for c in cuts):
        raise ValueError("Expected integer cut indices")
    if not all(
        isinstance(x, torch.Tensor)
        and x.dtype == torch.float32
        and torch.isfinite(x).all()
        for x in state.values()
    ):
        raise ValueError("Expected finite FP32 tensors")
    if set(state) == {"weight", "bias"}:
        rank = None
    elif set(state) == {"left", "right", "bias"}:
        rank = state["right"].shape[0]
        state = {
            "0.weight": state["right"],
            "1.weight": state["left"],
            "1.bias": state["bias"],
        }
    else:
        raise ValueError("Unsupported historical tensor schema")
    return cuts, rank, state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    for role in ("donor", "reader"):
        p.add_argument("--" + role, type=Path, required=True)
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    args = p.parse_args()
    if args.output.suffix != ".safetensors" or args.output.exists():
        p.error("Choose a new .safetensors path")
    cuts, rank, state = paper_weights(args.source, args.sha256)
    paths = (args.donor, args.reader)
    al = load_aligner(*paths)
    contracts = {
        "paper-v1-gemma-qwen27": [30, 32],
        "paper-v1-qwen27-gemma": [32, 30],
        "paper-v1-qwen4-qwen27": [16, 32],
        "paper-v1-qwen27-qwen4": [32, 16],
        "paper-v1-muse-gemma": [28, 30],
        "paper-v1-gemma-muse": [30, 28],
    }
    if getattr(al, "profile", None) not in contracts or contracts[al.profile] != cuts:
        raise ValueError("Historical cuts and tokenizer profile disagree")
    snapshots = manifest("backbones")
    for path, name in zip(paths, al.profile.split("-")[2:], strict=True):
        verify_snapshot(path, snapshots[name])
    models = [load_model(path, dtype=getattr(torch, args.dtype)) for path in paths]
    if any(
        not 0 < cut < text_config(model).num_hidden_layers
        for cut, model in zip(cuts, models)
    ):
        raise ValueError("Cut outside model")
    meta = binding(*models, al)
    meta.update(
        donor_cut=cuts[0],
        reader_cut=cuts[1],
        rank=rank,
        dtype=args.dtype,
        source_sha256=args.sha256,
        separate_bias=rank is not None,
    )
    bridge = make_bridge(*meta["dimensions"], rank)
    bridge.load_state_dict(state)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        output = Path(tmp) / "bound.safetensors"
        save_bridge(output, bridge, meta)
        os.link(output, args.output)
    print(
        json.dumps(
            dict(sha256=digest(args.output), profile=al.profile, rank=rank, cuts=cuts)
        )
    )


if __name__ == "__main__":
    main()
