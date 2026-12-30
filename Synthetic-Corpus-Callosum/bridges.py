"""Load a verified, inference-only bridge without either backbone."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BRIDGES = json.loads((ROOT / "registry/bridges.json").read_text())


def checkpoint(name):
    spec = BRIDGES[name]
    path = ROOT / "checkpoints" / f"{name}.safetensors"
    if not path.is_file() or path.stat().st_size < 1024:
        raise FileNotFoundError(f"Missing weights for {name}. Run git lfs pull --include='Synthetic-Corpus-Callosum/checkpoints/{name}.safetensors'")
    with path.open("rb") as stream:
        if hashlib.sha256(stream.read()).hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def load_bridge(name, device="cpu"):
    """Return a frozen FP32 affine map. Input shape [..., donor_width]."""
    import torch
    from safetensors import safe_open

    spec = BRIDGES[name]
    rank = spec.get("rank")
    expected = {"U", "V", "bias"} if rank else {"weight", "bias"}
    with safe_open(str(checkpoint(name)), framework="pt", device="cpu") as f:
        if set(f.keys()) != expected or f.metadata()["source_sha256"] != spec["source_sha256"]:
            raise ValueError("Unexpected tensor keys or provenance")
        state = {key: f.get_tensor(key) for key in f.keys()}
    if any(x.dtype != torch.float32 or not torch.isfinite(x).all() for x in state.values()):
        raise ValueError("Expected finite float32 parameters")
    with torch.device("meta"):
        width_in, width_out = spec["dimensions"]
        if rank:
            bridge = torch.nn.Sequential(
                torch.nn.Linear(width_in, rank, bias=False),
                torch.nn.Linear(rank, width_out),
            )
            state = {"0.weight": state["V"], "1.weight": state["U"], "1.bias": state["bias"]}
        else:
            bridge = torch.nn.Linear(width_in, width_out)
    bridge.load_state_dict(state, assign=True)
    return bridge.requires_grad_(False).to(device).eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["list", "verify"])
    parser.add_argument("name", nargs="?", choices=sorted(BRIDGES))
    args = parser.parse_args()
    for key in [args.name] if args.name else BRIDGES:
        entry = BRIDGES[key]
        if args.operation == "verify":
            load_bridge(key)
        print(key, entry["blocks"], entry["dimensions"], entry["alignment"], entry["sha256"])
