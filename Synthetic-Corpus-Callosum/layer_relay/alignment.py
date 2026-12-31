"""Strict causal token alignment for the training and decoding entry points."""

from __future__ import annotations

import json
import re

MODES = ("auto", "shared_ids", "causal_pieces", "causal_prefix")


def _spec(tok):
    if not hasattr(tok, "backend_tokenizer"):
        raise TypeError("Use a fast tokenizer with a serializable backend")
    obj = json.loads(tok.backend_tokenizer.to_str())
    # The backend's temporary batch settings do not define token identities.
    obj.pop("padding", None)
    obj.pop("truncation", None)
    if obj["model"].get("dropout"):
        raise ValueError("Stochastic BPE is incompatible with deterministic alignment")
    return obj


def _byte_alphabet():
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in printable]
    return dict(
        zip(map(chr, printable + list(range(256, 256 + len(rest)))), printable + rest)
    )


_ALPHABET = _byte_alphabet()


class _Codec:
    """Decode token bytes without UTF-8 replacement, whitespace cleanup or normalization."""

    def __init__(self, tok, spec):
        self.tok = tok
        self.vocab = tok.get_vocab()
        self.special = set(tok.all_special_ids) | {
            t["id"] for t in spec["added_tokens"] if t["special"]
        }
        added = {t["id"]: t["content"].encode() for t in spec["added_tokens"]}
        decoder = spec.get("decoder") or {}
        parts = decoder.get("decoders", [decoder])
        kinds = {item["type"] for item in parts if "type" in item}
        self.byte_level = "ByteLevel" in kinds
        if not self.byte_level and "ByteFallback" not in kinds:
            raise ValueError(
                "Cross-vocabulary modes require ByteLevel or SentencePiece byte fallback"
            )
        self.raw = {}
        for token, idx in self.vocab.items():
            if idx in self.special:
                continue
            if idx in added:
                data = added[idx]
            elif self.byte_level:
                data = bytes(_ALPHABET[c] for c in token)
            elif re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", token):
                data = bytes([int(token[3:5], 16)])
            else:
                data = token.replace("▁", " ").encode()
            self.raw[idx] = data
        # Tokenizer hash maps need not preserve iteration order. Multiple tokens
        # can decode to one byte. Prefer the model's actual byte alphabet.
        self.single = {}
        for idx in sorted(self.raw):
            value = self.raw[idx]
            if len(value) == 1:
                self.single.setdefault(value[0], idx)
        alphabet = (
            _ALPHABET if self.byte_level else {f"<0x{i:02X}>": i for i in range(256)}
        )
        for spelling, byte in alphabet.items():
            idx = self.vocab.get(spelling)
            if self.raw.get(idx) == bytes([byte]):
                self.single[byte] = idx

    def encode(self, data):
        try:
            ids = self.tok.encode(data.decode(), add_special_tokens=False)
        except UnicodeDecodeError:
            ids = []
        if not ids or any(i not in self.raw for i in ids) or self.join(ids) != data:
            try:
                ids = [self.single[b] for b in data]
            except KeyError as exc:
                raise ValueError(
                    "Donor cannot represent the requested bytes losslessly"
                ) from exc
        if not ids or self.join(ids) != data:
            raise ValueError("Failed donor byte round trip")
        return ids

    def encode_prefix(self, data):
        # Match the historical ByteLevel trainer at partial UTF-8 boundaries.
        # Tokenize the valid prefix normally, then BPE just the incomplete tail.
        try:
            data.decode()
        except UnicodeDecodeError as exc:
            if exc.reason != "unexpected end of data" or not self.byte_level:
                raise ValueError(
                    "Invalid UTF-8 for the historical ByteLevel protocol"
                ) from exc
            head = self.tok.encode(data[: exc.start].decode(), add_special_tokens=False)
            spelling = {byte: char for char, byte in _ALPHABET.items()}
            tail = "".join(spelling[b] for b in data[exc.start :])
            ids = head + [t.id for t in self.tok.backend_tokenizer.model.tokenize(tail)]
            if any(i not in self.raw for i in ids) or self.join(ids) != data:
                raise ValueError("Invalid donor prefix byte round trip")
            return ids
        return self.encode(data)

    def join(self, ids):
        return b"".join(self.raw[i] for i in ids)


class Aligner:
    """Endpoints are zero-based donor positions after each reader token."""

    def __init__(self, donor_tokenizer, reader_tokenizer, mode="auto"):
        if mode not in MODES:
            raise ValueError(f"Invalid alignment mode: {mode}")
        self.donor, self.reader = donor_tokenizer, reader_tokenizer
        a, b = _spec(self.donor), _spec(self.reader)
        same_ids = self.donor.get_vocab() == self.reader.get_vocab()
        same_base = a["model"].get("vocab") is not None and a["model"]["vocab"] == b[
            "model"
        ].get("vocab")
        shared = (
            same_ids
            and self.donor.special_tokens_map == self.reader.special_tokens_map
            and set(self.donor.all_special_ids) == set(self.reader.all_special_ids)
            and a == b
        )
        if mode == "auto" and (same_ids or same_base) and not shared:
            raise ValueError(
                "Shared vocabulary with mismatched tokenizer metadata. "
                "Verify the tokenizer snapshots and special-token roles before training."
            )
        if mode == "shared_ids" and not shared:
            raise ValueError(
                "Shared IDs require identical vocabularies, special tokens and tokenizer backends"
            )
        self.mode = (
            ("shared_ids" if shared else "causal_pieces") if mode == "auto" else mode
        )
        self.reader_ids = set(self.reader.get_vocab().values())
        if self.mode != "shared_ids":
            self._a, self._b = _Codec(self.donor, a), _Codec(self.reader, b)
            if self.mode == "causal_prefix" and not (
                self._a.byte_level and self._b.byte_level
            ):
                raise ValueError("Legacy prefix mode requires two ByteLevel tokenizers")

    def _check(self, ids):
        if any(i not in self.reader_ids for i in ids):
            raise ValueError("Unmapped reader token ID")

    def encode(self, text):
        ids = self.reader.encode(text, add_special_tokens=False)
        if self.mode == "shared_ids" and ids != self.donor.encode(
            text, add_special_tokens=False
        ):
            raise ValueError("The two tokenizers disagree on the prompt")
        return ids

    def _special(self, i):
        for key in ("eos_token_id", "bos_token_id"):
            if i == getattr(self.reader, key) and getattr(self.donor, key) is not None:
                return getattr(self.donor, key)
        token = self.reader.convert_ids_to_tokens(i)
        mapped = self._a.vocab.get(token)
        if mapped not in self._a.special:
            raise ValueError(
                "Unmapped reader special token; define a compatible template"
            )
        return mapped

    def piece(self, token):
        self._check([token])
        if self.mode == "shared_ids":
            return [token]
        if self.mode == "causal_prefix":
            raise ValueError("Prefix alignment needs the complete reader history")
        if token in self._b.special:
            return [self._special(token)]
        return self._a.encode(self._b.raw[token])

    def prefix(self, reader_ids):
        """Encode only the currently visible prefix. A special token separates BPE runs."""
        self._check(reader_ids)
        if self.mode != "causal_prefix":
            return self.plan(reader_ids)[0]
        out, buf = [], bytearray()
        for i in reader_ids:
            if i in self._b.special:
                if buf:
                    out.extend(self._a.encode_prefix(bytes(buf)))
                    buf.clear()
                out.append(self._special(i))
            else:
                buf.extend(self._b.raw[i])
        if buf:
            out.extend(self._a.encode_prefix(bytes(buf)))
        return out

    def plan(self, reader_ids):
        self._check(reader_ids)
        if self.mode == "shared_ids":
            return list(reader_ids), list(range(len(reader_ids)))
        ids, ends = [], []
        for j, token in enumerate(reader_ids):
            if self.mode == "causal_prefix":
                new = self.prefix(reader_ids[: j + 1])
                if len(new) <= len(ids) or new[: len(ids)] != ids:
                    raise ValueError(
                        "A retokenized prefix needs branching; use the legacy tree trainer"
                    )
                ids = new
            else:
                ids.extend(self.piece(token))
            ends.append(len(ids) - 1)
        return ids, ends


class _PaperAlignment(Aligner):
    """Reproduce the published plans, including stream BOS and loss exclusions."""

    def __init__(self, donor, reader, names, mode):
        from .data import Codec, Pieces
        from transformers import PreTrainedTokenizerFast

        paths = (donor, reader)
        self.profile = "-".join(("paper-v1", *names))
        self.mode = (
            "shared_ids" if set(names) == {"qwen4", "qwen27"} else "causal_pieces"
        )
        if mode not in ("auto", self.mode):
            raise ValueError("Mode conflicts with the verified tokenizer pair")
        a, b = (Codec(p, muse=n == "muse") for p, n in zip(paths, names))
        self.pieces = Pieces(a, b)
        self.donor, self.reader = [
            PreTrainedTokenizerFast(
                tokenizer_object=c.t,
                eos_token=c.t.id_to_token(c.eos),
                bos_token=c.t.id_to_token(c.bos) if c.bos is not None else None,
            )
            for c in (a, b)
        ]
        self.reader_ids = set(b.t.get_vocab().values())
        if self.mode == "shared_ids":
            # These two revisions differ in added tokens. Only common IDs can cross.
            av = a.t.get_vocab()
            self.reader_ids = {i for s, i in b.t.get_vocab().items() if av.get(s) == i}
        self.bos = b.bos

    def encode(self, text):
        ids = super().encode(text)
        if self.bos is not None and ids[:1] != [self.bos]:
            ids.insert(0, self.bos)
        return ids

    def plan(self, reader_ids):
        self._check(reader_ids)
        if self.mode == "shared_ids":
            return list(reader_ids), list(range(len(reader_ids)))
        donor, ends, _ = self.pieces.plan(reader_ids)
        return donor, ends

    def valid(self, ids, trajectory=False):
        if self.mode == "shared_ids":
            return tuple(i for i, t in enumerate(ids) if trajectory or t < 248044)
        return tuple(i for i, t in enumerate(ids) if t not in self.pieces.b.special)

    def piece(self, token):
        self._check([token])
        if self.mode == "shared_ids":
            return [token]
        return list(self.pieces.part(token))


def load_aligner(donor_path, reader_path, mode="auto"):
    """Select a paper contract by exact local tokenizer bytes, never directory name."""
    import hashlib
    from pathlib import Path
    from transformers import AutoTokenizer
    from .data import manifest

    known = {v: k for k, v in manifest("six_sources")["tokenizers"].items()}
    known["c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"] = "muse"
    paths = (donor_path, reader_path)
    names = []
    for path in paths:
        tok = Path(path) / "tokenizer.json"
        names.append(
            known.get(hashlib.sha256(tok.read_bytes()).hexdigest())
            if tok.is_file()
            else None
        )
    if set(names) in ({"qwen4", "qwen27"}, {"gemma", "qwen27"}, {"muse", "gemma"}):
        return _PaperAlignment(*paths, names, mode)
    return Aligner(
        *(
            AutoTokenizer.from_pretrained(p, use_fast=True, trust_remote_code=False)
            for p in paths
        ),
        mode=mode,
    )
