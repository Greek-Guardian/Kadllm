"""Boundary, ancestry, causality, teacher-index and next-logit regression checks."""

import json
import random
import sys
import numpy as np
import torch
from base_kl import kl
from common_endpoints import intersect_ends
from common_endpoint_train import CommonPair, branch_forward, gather, ROOT, raw
from cross_family_grid import layers, tensor


def cuts(data, indices):
    return [data[a:b] for a, b in zip([0] + indices, indices + [len(data)])]


def synthetic():
    r = random.Random(811)
    for _ in range(2000):
        n = r.randint(1, 80)
        data = bytes(r.randrange(256) for _ in range(n))
        ac = sorted(r.sample(range(1, n), r.randrange(n)))
        bc = sorted(r.sample(range(1, n), r.randrange(n)))
        pairs = intersect_ends(cuts(data, ac), cuts(data, bc))
        # Naive independent oracle compares consumed byte strings, not token ranks.
        left = cuts(data, ac)
        right = cuts(data, bc)
        prefix_to_i = {b"".join(left[: i + 1]): i for i in range(len(left))}
        oracle = [
            (prefix_to_i[p], j)
            for j in range(len(right))
            if (p := b"".join(right[: j + 1])) in prefix_to_i
        ]
        assert pairs == oracle
    assert intersect_ends([b"a", b"bc", b"d", b"e"], [b"ab", b"c", b"de"]) == [
        (1, 1),
        (3, 2),
    ]


@torch.inference_mode()
def main(key):
    synthetic()
    pair = CommonPair(key)
    aln = pair.aln
    count = shared = unstable = 0
    for row in raw("val"):
        ids = pair.article(row)[0].tolist()
        p = aln.plan(ids)
        assert len(p.pairs) >= 16
        count += len(ids)
        shared += len(p.pairs)
        unstable += p.unstable
    cases = [
        "人民法院知识产权",
        "用户的知识产权受到保护。",
        "ABC 123\n中文🙂 mixed spaces!",
        "    가나다 日本語 A\tword...\n",
        "renormalization isn't the same as tokenization.",
    ]
    max_rel = 0.0
    branches = 0
    checks = 0
    eos = aln.b.eos_token_id
    for text in cases:
        ids = aln.b.encode(text, add_special_tokens=False)
        full = aln.a.encode(text, add_special_tokens=False)
        p = aln.plan(ids)
        h = pair.aligned_plans([p])
        bbytes = b""
        for j, t in enumerate(ids):
            bbytes += aln.bbytes[t]
            native = aln.encode_prefix(bbytes)
            node = p.at_b[j]
            path = []
            while node >= 0:
                path.append(p.ids[node])
                node = p.parents[node]
            assert path[::-1] == native
            branches += native != full[: len(native)]
            gold = (
                pair.a(tensor(native), use_cache=False)
                .last_hidden_state[:, -1, :]
                .float()
            )
            rel = (h[:, j].float() - gold).norm() / gold.norm().clamp_min(1e-8)
            max_rel = max(max_rel, float(rel))
            checks += 1
            assert rel < 0.045, (text, j, float(rel))
        b = tensor(ids)
        y = pair.b(b, use_cache=False).last_hidden_state
        with layers(pair.b, 0, pair.j + 1, False):
            lower = pair.b(b, use_cache=False).last_hidden_state
        assert torch.equal(pair.hidden(lower), y), (
            "Splitting receiver changed its forward"
        )
        pos = pair.positions([p])
        logits = pair.head(pair.hidden(pair.m(h))).float()
        teacher = pair.head(y).float()
        got = kl(gather(logits, pos), gather(teacher, pos))
        independent = []
        for _, j in p.pairs[-16:]:
            native_logits = pair.head(
                pair.b(tensor(ids[: j + 1]), use_cache=False).last_hidden_state[:, -1:]
            ).float()
            lp = native_logits.log_softmax(-1)
            ls = logits[:, j : j + 1].log_softmax(-1)
            independent.append((lp.exp() * (lp - ls)).sum())
        check = torch.stack(independent).mean()
        assert torch.allclose(got, check, atol=0.05, rtol=0.02), (got, check)
        # EOS consumes exactly one position on both clocks and is never supervised.
        ep = aln.plan(ids + [eos] + ids)
        assert len(ep.at_b) == len(ids) * 2 + 1 and len(ids) not in [
            j for _, j in ep.pairs
        ]
    if not aln.identical:
        assert branches > 0
    report = dict(
        random_cases=2000,
        validation_rows=120,
        validation_positions=count,
        causal_common_positions=shared,
        unstable_common_positions=unstable,
        prefix_forwards=checks,
        branched_prefixes=branches,
        max_relative_hidden_error=max_rel,
    )
    out = ROOT / key / "audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
