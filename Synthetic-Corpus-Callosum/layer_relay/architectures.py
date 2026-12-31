"""Text-only adapters for unquantized, frozen Hugging Face checkpoints."""

from copy import copy
from dataclasses import replace

import torch
from torch import nn

_DENSE = {"llama", "qwen2", "qwen3"}
_SPECIAL = {"qwen3_5_text", "gemma4_text", "muse_glimmer_text"}
_MULTIMODAL = {"qwen3_5", "gemma4", "muse_glimmer"}


def text_config(model):
    cfg = model.config
    return getattr(cfg, "text_config", cfg)


def load_model(
    path, *, dtype=torch.float32, attn_implementation="sdpa", use_safetensors=True
):
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
    )

    if use_safetensors is not True:
        raise ValueError("Only safetensors model snapshots are supported")
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=False)
    if cfg.model_type in _MULTIMODAL:
        loader = AutoModelForImageTextToText
    elif cfg.model_type == "muse_glimmer_text":
        raise ValueError("Muse requires the full muse_glimmer container")
    elif cfg.model_type in _DENSE | _SPECIAL:
        loader = AutoModelForCausalLM
    else:
        raise ValueError(f"Unsupported architecture: {cfg.model_type}")
    model = loader.from_pretrained(
        path,
        config=cfg,
        dtype=dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=False,
        use_safetensors=True,
    )
    return model.eval().requires_grad_(False)


def core(model, cut):
    base = getattr(model, "model", model)
    base = getattr(base, "language_model", base)
    cfg = base.config
    if cfg.model_type not in _DENSE | _SPECIAL:
        raise ValueError(f"Unsupported decoder: {cfg.model_type}")
    if getattr(cfg, "num_kv_shared_layers", 0) or getattr(
        cfg, "hidden_size_per_layer_input", 0
    ):
        raise ValueError(
            "The cut would leave a shared-KV or per-layer embedding bypass"
        )
    if cfg.model_type in _DENSE and (
        getattr(cfg, "use_sliding_window", False)
        or any(t != "full_attention" for t in (getattr(cfg, "layer_types", None) or []))
    ):
        raise ValueError("Use full attention for this dense decoder")
    if not 0 < cut < len(base.layers):
        raise ValueError("Cut must count completed blocks strictly inside the model")
    if len({p.device for p in base.parameters()}) != 1:
        raise ValueError("Place each text backbone on a single device")
    return base


def _clone(module):
    # Own the registry and layer numbering but share all frozen tensors.
    out = copy(module)
    out._modules = module._modules.copy()
    return out


def segment(base, start, end):
    """Keep the absolute layer schedule while numbering cache slots locally."""
    part = _clone(base)
    part.config = copy(base.config)
    blocks = base.layers[start:end]
    if getattr(base.config, "is_heterogeneous", False):
        spec = base.config._heterogeneity_spec
        rebased = {
            i - start: v
            for i, v in spec.per_layer_overrides.items()
            if start <= i < start + len(blocks)
        }
        part.config._heterogeneity_spec = replace(spec, per_layer_overrides=rebased)
    part.config.num_hidden_layers = len(blocks)
    for key in ("layer_types", "layer_rope_theta"):
        schedule = getattr(base.config, key, None)
        if schedule is not None:
            setattr(part.config, key, schedule[start:end])
    if hasattr(base, "first_kv_shared_layer_idx"):
        part.first_kv_shared_layer_idx = len(blocks)
    if hasattr(base, "unique_layer_types"):
        part.unique_layer_types = set(part.config.layer_types)
    part.layers = nn.ModuleList()
    for i, source in enumerate(blocks):
        layer = _clone(source)
        for attr in ("self_attn", "linear_attn"):
            mixer = getattr(source, attr, None)
            if mixer is not None:
                aligned = _clone(mixer)
                aligned.layer_idx = i
                aligned.config = part.config
                setattr(layer, attr, aligned)
        part.layers.append(layer)
    if start == 0:
        part.norm = nn.Identity()
    return part


class _ScaledHead(nn.Module):
    """Preserve native post-projection scaling in both KL and decoding."""

    def __init__(self, head, multiplier, cap):
        super().__init__()
        self.head = head
        self.in_features = head.in_features
        self.multiplier = multiplier
        self.cap = cap

    @property
    def weight(self):
        return self.head.weight

    def forward(self, states):
        logits = self.head(states)
        if self.multiplier is not None:
            logits = logits * self.multiplier
        if self.cap:
            logits = self.cap * torch.tanh(logits / self.cap)
        return logits


def output_head(model):
    head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Linear):
        raise ValueError("Expected a linear reader projection")
    cfg = text_config(model)
    cap = getattr(cfg, "final_logit_softcapping", None)
    mult = getattr(cfg, "output_multiplier", None)
    if cfg.model_type == "muse_glimmer_text" and mult is None:
        raise ValueError("Muse requires its native output multiplier")
    if cap or mult is not None:
        return _ScaledHead(head, mult, cap)
    return head
