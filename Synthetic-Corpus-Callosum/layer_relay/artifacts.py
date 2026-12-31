"""Portable bridge format. Never serialize paths, prompts, or Python objects."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
from torch import nn
from .architectures import text_config
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(model, tokenizer):
    # Hash each tensor in bounded transfers, including the reader's output head.
    h = hashlib.sha256()
    h.update(tokenizer.backend_tokenizer.to_str().encode())
    h.update(json.dumps(tokenizer.special_tokens_map, sort_keys=True).encode())
    cfg = model.config.to_dict()
    for key in (
        "_name_or_path",
        "transformers_version",
        "_commit_hash",
        "architectures",
    ):
        cfg.pop(key, None)
    h.update(json.dumps(cfg, sort_keys=True, default=str).encode())
    for name, tensor in model.state_dict().items():
        h.update(str((name, tuple(tensor.shape), tensor.dtype)).encode())
        for part in tensor.detach().reshape(-1).split(4 * 1024 * 1024):
            h.update(part.contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def reader_eos_ids(reader, aligner):
    """Resolve the actual greedy stop set once, using generation config first."""
    ids = getattr(getattr(reader, "generation_config", None), "eos_token_id", None)
    if ids is None:
        ids = aligner.reader.eos_token_id
    if not isinstance(ids, (list, tuple)):
        ids = [ids]
    if not ids or any(
        type(i) is not int
        or not 0 <= i < reader.lm_head.weight.shape[0]
        or i not in aligner.reader_ids
        for i in ids
    ):
        raise ValueError("Invalid reader EOS IDs")
    return sorted(set(ids))


def binding(donor, reader, aligner):
    return dict(
        format=1,
        mode=aligner.mode,
        reader_eos_ids=reader_eos_ids(reader, aligner),
        donor_hash=fingerprint(donor, aligner.donor),
        reader_hash=fingerprint(reader, aligner.reader),
        dimensions=[text_config(donor).hidden_size, text_config(reader).hidden_size],
        alignment_profile=getattr(aligner, "profile", "generic"),
        add_special_tokens=False,
    )


def make_bridge(width_in, width_out, rank):
    if rank is None:
        return nn.Linear(width_in, width_out)
    if type(rank) is not int or not 1 <= rank <= min(width_in, width_out):
        raise ValueError("Rank outside the interface dimensions")
    return nn.Sequential(
        nn.Linear(width_in, rank, bias=False), nn.Linear(rank, width_out)
    )


def save_bridge(path, bridge, meta):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        state = {
            k: v.detach().cpu().contiguous() for k, v in bridge.state_dict().items()
        }
        if not all(torch.isfinite(t).all() for t in state.values()):
            raise ValueError("Nonfinite parameters")
        save_file(state, tmp, metadata={"relay": json.dumps(meta, sort_keys=True)})
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def bridge_metadata(path):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        raw = (f.metadata() or {}).get("relay")
    if not raw:
        raise ValueError(
            "Expected portable relay metadata. For legacy weights use bridges.py"
        )
    return json.loads(raw)


def load_bridge(path, donor, reader, aligner):
    meta = bridge_metadata(path)
    meta.setdefault("alignment_profile", "generic")
    expected = binding(donor, reader, aligner)
    for k, v in expected.items():
        # Python equality would accept true and 1.0 as the token ID 1.
        if json.dumps(meta.get(k), sort_keys=True) != json.dumps(v, sort_keys=True):
            raise ValueError(f"Checkpoint mismatch: {k}")
    for role, model in (("donor", donor), ("reader", reader)):
        cut = meta[role + "_cut"]
        if type(cut) is not int or not 1 <= cut < text_config(model).num_hidden_layers:
            raise ValueError("Invalid cut")
    bridge = make_bridge(*expected["dimensions"], meta["rank"])
    if meta.get("separate_bias", False):
        if meta["rank"] is None:
            raise ValueError("Separate bias requires a factorized map")
        from .bind import SeparateBias

        bridge = SeparateBias(*bridge)
    state = load_file(str(path))
    if not all(
        t.dtype == torch.float32 and torch.isfinite(t).all() for t in state.values()
    ):
        raise ValueError("Expected finite FP32 weights")
    bridge.load_state_dict(state)
    return bridge.eval().requires_grad_(False), meta
