"""Reject dangling surrogate prefixes just as the donor tokenizer does."""

import torch


def valid_prefix(data):
    try:
        data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        return exc.reason == "unexpected end of data" and exc.end == len(data)
    return True


def strict_mask(self, pending, eos_allowed):
    if pending:
        first = pending[0]
        full_len = 2 if first < 224 else 3 if first < 240 else 4
        state = (
            full_len - len(pending),
            first if len(pending) == 1 and first in (224, 237, 240, 244) else None,
        )
    else:
        state = (0, None)
    key = (state, eos_allowed)
    if key not in self.mask_cache:
        valid = [
            i for i, piece in self.align.bbytes.items() if valid_prefix(pending + piece)
        ]
        if eos_allowed and not pending:
            valid.append(self.bt.eos_token_id)
        mask = torch.zeros(self.head.weight.shape[0], dtype=torch.bool)
        mask[valid] = True
        self.mask_cache[key] = mask.to(self.dev)
    return self.mask_cache[key]
