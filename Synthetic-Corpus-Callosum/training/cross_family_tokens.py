"""Causal byte-preserving retokenization of one receiver token at a time."""

from functools import lru_cache


class TokenRelay:
    def __init__(self, source, receiver):
        self.source = source
        self.receiver = receiver
        self.special = set(receiver.all_special_ids)
        # Both selected tokenizers use the reversible GPT-2 byte alphabet.
        visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        missing = [value for value in range(256) if value not in visible]
        self.byte = dict(
            zip(
                map(chr, visible + list(range(256, 256 + len(missing)))),
                visible + missing,
            )
        )

    @lru_cache(maxsize=None)
    def expand(self, token_id):
        if token_id in self.special:
            for role in ("bos", "eos", "pad"):
                if token_id == getattr(self.receiver, role + "_token_id"):
                    equivalent = getattr(self.source, role + "_token_id")
                    if equivalent is not None:
                        return (equivalent,)
            spelling = self.receiver.convert_ids_to_tokens(token_id)
            ids = self.source.encode(spelling, add_special_tokens=False)
            if self.source.decode(ids, clean_up_tokenization_spaces=False) != spelling:
                raise ValueError(f"Unmapped control token {token_id}")
            return tuple(ids)
        piece = self.receiver.convert_ids_to_tokens(token_id)
        raw = bytes(self.byte[c] for c in piece)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            # Preserve a partial code point through BPE on its byte alphabet.
            ids = [t.id for t in self.source.backend_tokenizer.model.tokenize(piece)]
        else:
            ids = self.source.encode(text, add_special_tokens=False)
        recovered = "".join(self.source.convert_ids_to_tokens(ids))
        if recovered != piece:
            # The tokenizer normalizer can change Unicode spelling. Bypass it
            # only for those pieces so both branches keep identical bytes.
            ids = [t.id for t in self.source.backend_tokenizer.model.tokenize(piece)]
            recovered = "".join(self.source.convert_ids_to_tokens(ids))
        if recovered != piece or not ids:
            raise ValueError(f"Non-reversible expansion for token {token_id}")
        return tuple(ids)

    def sequence(self, ids):
        expanded, endpoints = [], []
        for token in ids:
            expanded.extend(self.expand(int(token)))
            endpoints.append(len(expanded) - 1)
        return expanded, endpoints
