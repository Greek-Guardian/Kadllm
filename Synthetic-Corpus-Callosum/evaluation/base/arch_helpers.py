import torch
import numpy as np
from contextlib import contextmanager


def gather(h, indices):
    return h[torch.arange(len(indices), device=h.device)[:, None], indices]


def branch_forward(stack, plans):
    dev = next(stack.parameters()).device
    width = max(len(p.ids) for p in plans)
    ids = np.zeros((len(plans), width), np.int64)
    depths = ids.copy()
    tree = any(
        len(p.parents) > 1
        and np.any(np.asarray(p.parents)[1:] != np.arange(len(p.parents) - 1))
        for p in plans
    )
    mask = np.zeros((len(plans), 1, width, width), bool) if tree else None
    for i, p in enumerate(plans):
        n = len(p.ids)
        ids[i, :n] = p.ids
        depths[i, :n] = p.depths
        if tree:
            mask[i, 0, :n, :n] = p.mask()
            if n < width:
                mask[i, 0, n:, 0] = True
    kwargs = {}
    if tree:
        # Transformers treats a supplied 4D mask as final. Explicit 0/-inf
        # makes both attention and position clocks independent of node layout.
        mask = torch.from_numpy(mask).to(dev)
        kwargs["attention_mask"] = torch.zeros(
            mask.shape, dtype=next(stack.parameters()).dtype, device=dev
        ).masked_fill_(~mask, float("-inf"))
    return stack(
        torch.from_numpy(ids).to(dev),
        position_ids=torch.from_numpy(depths).to(dev),
        use_cache=False,
        **kwargs,
    ).last_hidden_state


@contextmanager
def layers(stack, start, end, normalize=True):
    original, norm = stack.layers, stack.norm
    kinds = getattr(stack.config, "layer_types", None)
    try:
        stack.layers = original[start:end]
        if kinds is not None:
            stack.config.layer_types = kinds[start:end]
        if not normalize:
            stack.norm = torch.nn.Identity()
        yield stack
    finally:
        stack.layers, stack.norm = original, norm
        if kinds is not None:
            stack.config.layer_types = kinds
