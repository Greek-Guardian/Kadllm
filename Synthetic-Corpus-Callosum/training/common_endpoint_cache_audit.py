"""Independent end-to-end checks against the actual stored training features."""

import json
import itertools
import sys
from pathlib import Path

import numpy as np
import torch
from common_endpoint_train import CommonPair, ROOT, gather, branch_forward
from common_endpoint_data import LLAMA, SMOL
from common_endpoints import Plan
from cross_family_grid import tensor
from base_kl import kl


@torch.inference_mode()
def main(key):
    pair = CommonPair(key)
    root = ROOT / key
    (cache,) = list((root / "train").glob("features-*"))
    prefix = "enwiki"
    assert (cache / f"{prefix}.ready").exists()
    features = [
        np.load(cache / f"{prefix}-{name}.npy", mmap_mode="r")
        for name in ("donor", "teacher", "positions")
    ]
    domain = next(
        r
        for r in json.loads((root / "plans" / "READY.json").read_text())
        if r["source"] == prefix
    )
    compiled = np.load(root / "plans" / domain["chunks"][0]["file"])
    name = LLAMA if pair.names[1] == SMOL else pair.names[1]
    raw = np.load(Path("cross-family-corpus") / name / f"{prefix}.npy", mmap_mode="r")
    plans = []
    batch = []
    checks = 0
    maximum = 0
    for row in (0, 1, 3):
        ids = raw[compiled["indices"][row]].tolist()
        p = pair.aln.plan(ids)
        pos = np.array([j for _, j in p.pairs[-16:]])
        assert np.array_equal(pos, features[2][row])
        # All stored row indices (including skips in the corpus) point to the correct B teacher.
        native = pair.b(tensor(ids), use_cache=False).last_hidden_state[0, pos]
        cached = torch.from_numpy(features[1][row].copy()).cuda().view(torch.bfloat16)
        err = float((native.float() - cached.float()).norm() / native.float().norm())
        assert err < 0.04, err
        plans.append(p)
        batch.append(ids)
        checks += len(pos)
    packed = pair.aligned_plans(plans)
    for i, row in enumerate((0, 1, 3)):
        gold = torch.from_numpy(features[0][row].copy()).cuda().view(torch.bfloat16)
        err = float((packed[i].float() - gold.float()).norm() / gold.float().norm())
        maximum = max(err, maximum)
        assert err < 0.04, err
    # Perturb every nonancestor simultaneously; the selected state must stay bit-identical.
    p = next(
        (
            p
            for p in plans
            if any(parent != node - 1 for node, parent in enumerate(p.parents))
        ),
        plans[0],
    )
    choices = [n for n, parent in enumerate(p.parents) if parent != n - 1]
    node = choices[0] if choices else p.at_b[len(p.at_b) // 2]
    ancestors = p.mask()[node]
    ids = list(p.ids)
    for i in np.flatnonzero(~ancestors):
        ids[i] = (ids[i] + 17) % len(pair.aln.abytes)
    alt = Plan(ids, p.parents, p.depths, p.at_b, p.pairs)
    hs = branch_forward(pair.a, [p, alt])
    assert torch.equal(hs[0, node], hs[1, node])
    out = dict(
        cache_rows=3,
        teacher_logit_positions=checks,
        masked_nodes_changed=int((~ancestors).sum()),
        unaffected_state_bit_exact=True,
        max_relative_donor_error=maximum,
    )
    (root / "cache-audit.json").write_text(json.dumps(out, indent=2))
    print(out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
