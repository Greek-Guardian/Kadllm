"""Native BPE alignment on byte ends, with prefix-only donor states between ends."""

from bisect import bisect_left
from itertools import accumulate
from dataclasses import dataclass
import json
import numpy as np


def intersect_ends(a, b):
    """Return inclusive token indices, in order, for every equal positive byte end."""
    ae, be = list(accumulate(map(len, a))), list(accumulate(map(len, b)))
    if not ae or not be or ae[-1] != be[-1] or b"".join(a) != b"".join(b):
        raise ValueError("Token streams do not spell the same bytes")
    i = j = 0
    result = []
    while i < len(ae) and j < len(be):
        if ae[i] == be[j]:
            result.append((i, j))
            i += 1
            j += 1
        elif ae[i] < be[j]:
            i += 1
        else:
            j += 1
    # Independent oracle: intersect byte offsets and look up each side separately.
    oracle = [
        (bisect_left(ae, k), bisect_left(be, k)) for k in sorted(set(ae) & set(be))
    ]
    assert result == oracle and result[-1] == (len(a) - 1, len(b) - 1)
    return result


@dataclass
class Plan:
    ids: list
    parents: list
    depths: list
    at_b: list
    pairs: list
    unstable: int = 0

    def mask(self):
        n = len(self.ids)
        mask = np.eye(n, dtype=np.bool_)
        for node, p in enumerate(self.parents):
            if p >= 0:
                mask[node, :node] = mask[p, :node]
        return mask


class Alignment:
    def __init__(self, a, b):
        self.a, self.b = a, b
        vis = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        missing = [v for v in range(256) if v not in vis]
        alphabet = dict(
            zip(map(chr, vis + list(range(256, 256 + len(missing)))), vis + missing)
        )
        self.char = {v: k for k, v in alphabet.items()}

        def table(tok):
            return {
                i: bytes(alphabet[c] for c in s)
                for s, i in tok.backend_tokenizer.get_vocab(
                    with_added_tokens=False
                ).items()
            }

        self.abytes, self.bbytes = table(a), table(b)
        da, db = [json.loads(t.backend_tokenizer.to_str()) for t in (a, b)]
        self.identical = (
            self.abytes == self.bbytes
            and da["pre_tokenizer"] == db["pre_tokenizer"]
            and da["normalizer"] == db["normalizer"]
            and [
                tuple(m.split(" ") if isinstance(m, str) else m)
                for m in da["model"]["merges"]
            ]
            == [
                tuple(m.split(" ") if isinstance(m, str) else m)
                for m in db["model"]["merges"]
            ]
        )

    def encode_prefix(self, data):
        try:
            text = data.decode()
            return self.a.encode(text, add_special_tokens=False)
        except UnicodeDecodeError as exc:
            if exc.end != len(data) or exc.reason != "unexpected end of data":
                raise
            ids = self.a.encode(data[: exc.start].decode(), add_special_tokens=False)
            spelling = "".join(self.char[v] for v in data[exc.start :])
            return ids + [
                t.id for t in self.a.backend_tokenizer.model.tokenize(spelling)
            ]

    def piece_ids(self, token):
        """显式备选路径：只对当前 B 词元的字节重分词，供增量解码追加。"""
        token = int(token)
        if token == self.b.eos_token_id:
            if self.a.eos_token_id is None:
                raise ValueError("Donor EOS is missing")
            return [self.a.eos_token_id]
        if token not in self.bbytes:
            raise ValueError(f"Unmapped reader token: {token}")
        raw = self.bbytes[token]
        try:
            ids = self.encode_prefix(raw)
        except UnicodeDecodeError:
            # 片段可能从 UTF-8 续字节开始，不能通过替换字符解码。
            if not hasattr(self, "_single_bytes"):
                self._single_bytes = {
                    s[0]: i for i, s in self.abytes.items() if len(s) == 1
                }
            try:
                ids = [self._single_bytes[c] for c in raw]
            except KeyError as exc:
                raise ValueError("Missing byte fallback") from exc
        if not ids or any(i not in self.abytes for i in ids):
            raise ValueError("Empty piece or unmapped donor token")
        if b"".join(self.abytes[i] for i in ids) != raw:
            raise ValueError("Piece does not preserve reader bytes")
        return ids

    def piece_plan(self, ids):
        """逐 B 词元独立切分，A 连续前向。监督位置另由原 plan 确定。"""
        nodes, ends = [], []
        for token in ids:
            nodes.extend(self.piece_ids(token))
            ends.append(len(nodes) - 1)
        n = len(nodes)
        return Plan(nodes, list(range(-1, n - 1)), list(range(n)), ends, [])

    def eligible(self, ids, tail):
        shared = 0
        for part in self.parts(ids):
            if not part:
                continue
            try:
                data = b"".join(self.bbytes[i] for i in part)
                text = data.decode()
                if self.b.encode(text, add_special_tokens=False) != part:
                    return False
                aa = (
                    part
                    if self.identical
                    else self.a.encode(text, add_special_tokens=False)
                )
                ends = intersect_ends(
                    [self.abytes[i] for i in aa], [self.bbytes[i] for i in part]
                )
            except (KeyError, UnicodeError, ValueError):
                return False
            shared += len(ends)
        return shared >= tail

    def parts(self, ids):
        part = []
        for i in ids:
            if i == self.b.eos_token_id:
                yield part
                part = []
            else:
                part.append(int(i))
        yield part

    def plan(self, ids):
        nodes = []
        parents = []
        depths = []
        at = []
        pairs = []
        root = -1
        unstable = 0

        def append(p, t):
            n = len(nodes)
            nodes.append(t)
            parents.append(p)
            depths.append(0 if p < 0 else depths[p] + 1)
            return n

        for s, part in enumerate(self.parts(ids)):
            if s:
                root = append(root, self.a.eos_token_id)
                at.append(root)
            if not part:
                continue
            bpieces = [self.bbytes[i] for i in part]
            data = b"".join(bpieces)
            aa = (
                part
                if self.identical
                else self.a.encode(data.decode(), add_special_tokens=False)
            )
            apieces = [self.abytes[t] for t in aa]
            ends = dict((j, i) for i, j in intersect_ends(apieces, bpieces))
            base = root
            native = []
            for t in aa:
                root = append(root, t)
                native.append(root)
            branches = {}
            pos = 0
            for j, piece in enumerate(bpieces):
                pos += len(piece)
                prefix = None if self.identical else self.encode_prefix(data[:pos])
                stable = j in ends and (self.identical or prefix == aa[: ends[j] + 1])
                if stable:
                    node = native[ends[j]]
                    pairs.append((node, len(at)))
                else:
                    unstable += int(j in ends)
                    assert b"".join(self.abytes[t] for t in prefix) == data[:pos]
                    n = 0
                    while n < min(len(aa), len(prefix)) and aa[n] == prefix[n]:
                        n += 1
                    node = native[n - 1] if n else base
                    for t in prefix[n:]:
                        key = node, t
                        if key not in branches:
                            branches[key] = append(node, t)
                        node = branches[key]
                at.append(node)
        assert len(at) == len(ids)
        return Plan(nodes, parents, depths, at, pairs, unstable)
