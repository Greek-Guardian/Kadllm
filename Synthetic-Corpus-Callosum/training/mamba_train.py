"""Train the two frozen Base backbones with a fitted affine relay."""

from collections import defaultdict
from contextlib import contextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer

from base_kl import Bridge, kl
from heavy_relay_train import CYCLE, atomic_save, lr_at
from long_relay import raw

ASSETS = Path("cross-family-assets")
WORK = Path("mamba-next")
MODELS = ("mamba-2.8b-hf", "pythia-2.8b")
BATCH = 256
STEPS = 10000


class Backbone:
    def __init__(self, name):
        m = (
            AutoModelForCausalLM.from_pretrained(
                ASSETS / name,
                dtype=torch.bfloat16,
                device_map={"": torch.cuda.current_device()},
            )
            .eval()
            .requires_grad_(False)
        )
        if name == MODELS[0]:
            self.net, self.head, self.norm = m.backbone, m.lm_head, "norm_f"
        else:
            self.net, self.head, self.norm = m.gpt_neox, m.embed_out, "final_layer_norm"
        self.width = self.net.config.hidden_size
        self.cuts = [len(self.net.layers) * q // 4 - 1 for q in (1, 2, 3)]

    @contextmanager
    def segment(self, start=None, stop=None):
        layers = self.net.layers
        norm = getattr(self.net, self.norm)
        try:
            self.net.layers = layers[start:stop]
            if stop is not None:
                setattr(self.net, self.norm, torch.nn.Identity())
            yield
        finally:
            self.net.layers = layers
            setattr(self.net, self.norm, norm)

    def prefix(self, ids, cut):
        with self.segment(stop=cut + 1):
            return self.net(ids, use_cache=False).last_hidden_state

    def suffix(self, features, cut):
        with self.segment(start=cut + 1):
            return self.net(
                inputs_embeds=features.to(
                    torch.float32
                    if self.norm == "norm_f" and self.net.config.residual_in_fp32
                    else self.head.weight.dtype
                ),
                use_cache=False,
            ).last_hidden_state


def tokenize_text(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    return torch.tensor([ids], device="cuda")


def positions(ids, excluded):
    ordinary = ~torch.isin(ids, excluded)
    assert ordinary.sum(-1).min() >= 16
    return (
        torch.arange(ids.shape[1], device=ids.device)
        .expand_as(ids)
        .masked_fill(~ordinary, -1)
        .topk(16)
        .values.flip(-1)
    )


def at(h, pos):
    return h[torch.arange(len(h), device=h.device)[:, None], pos]


def objective(a, b, bridge, cuts, ids, excluded):
    pos = positions(ids, excluded)
    with torch.no_grad():
        h = a.prefix(ids, cuts[0])
        teacher = b.head(
            at(b.net(ids, use_cache=False).last_hidden_state, pos).to(
                b.head.weight.dtype
            )
        ).float()
    student = b.head(
        at(b.suffix(bridge.linear(h.float()), cuts[1]), pos).to(b.head.weight.dtype)
    ).float()
    return kl(student, teacher)


@torch.no_grad()
def search(a, b, tok, excluded, out):
    rows = json.loads((WORK / "config/single-pass-cases/mamba-grid.json").read_text())
    domains = defaultdict(list)
    for r in rows:
        domains[r["source"]].append(tokenize_text(tok, r["text"])[:, :192])
    fit = [ids for group in domains.values() for ids in group[:8]]
    select = [ids for group in domains.values() for ids in group[8:]]
    assert len(fit) == 48 and len(select) == 24
    xs = {
        i: torch.cat([a.prefix(ids, i)[0, ::3].float() for ids in fit]) for i in a.cuts
    }
    ys = {
        j: torch.cat([b.prefix(ids, j)[0, ::3].float() for ids in fit]) for j in b.cuts
    }
    candidates = []
    for i in a.cuts:
        x = xs[i]
        cx = x - x.mean(0)
        for j in b.cuts:
            y = ys[j]
            cy = y - y.mean(0)
            u, _, vh = torch.linalg.svd(cy.T @ cx, full_matrices=False, driver="gesvd")
            w = (u @ vh) * (cy.norm() / cx.norm())
            m = Bridge(a.width, b.width).cuda()
            m.linear.weight.copy_(w)
            m.linear.bias.copy_(y.mean(0) - w @ x.mean(0))
            score = np.mean(
                [objective(a, b, m, (i, j), ids, excluded).item() for ids in select]
            )
            candidates.append(dict(cuts=[i, j], kl=float(score)))
            print("grid", i, j, score, flush=True)
            if score == min(e["kl"] for e in candidates):
                atomic_save(
                    dict(cuts=(i, j), bridge=m.cpu().state_dict()), out / "grid-best.pt"
                )
    (out / "grid.json").write_text(json.dumps(candidates, indent=2))


def main(key):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(hours=2))
    world = dist.get_world_size()
    torch.manual_seed(811)
    names = MODELS if key == "mamba-pythia" else MODELS[::-1]
    assert key in ("mamba-pythia", "pythia-mamba")
    ta, tb = [AutoTokenizer.from_pretrained(ASSETS / n) for n in names]
    assert ta.backend_tokenizer.to_str() == tb.backend_tokenizer.to_str()
    assert ta.eos_token_id == tb.eos_token_id == 0
    excluded = torch.tensor(
        sorted(set(ta.all_special_ids + tb.all_special_ids)), device="cuda"
    )
    a, b = map(Backbone, names)
    out = WORK / key
    out.mkdir(exist_ok=True)
    if rank == 0 and not (out / "grid.json").exists():
        search(a, b, tb, excluded, out)
    dist.barrier()
    grid = torch.load(out / "grid-best.pt", map_location="cpu", weights_only=True)
    cuts = grid["cuts"]
    m = Bridge(a.width, b.width).cuda()
    m.load_state_dict(grid["bridge"])
    opt = torch.optim.AdamW(
        [
            dict(params=[m.linear.weight], weight_decay=0.01),
            dict(params=[m.linear.bias], weight_decay=0.0),
        ],
        lr=1e-4,
        fused=True,
    )
    config = dict(
        models=names,
        cuts=cuts,
        training=dict(
            steps=STEPS,
            global_batch=BATCH,
            length=512,
            matrix_weight_decay=0.01,
            bias_weight_decay=0.0,
        ),
    )
    latest = out / "latest.pt"
    start = 0
    best = float("inf")
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        assert state["config"] == config
        start, best = state["step"], state["best"]
        m.load_state_dict(state["bridge"])
        opt.load_state_dict(state["optim"])
    old = AutoTokenizer.from_pretrained("Qwen3-4B-Base")
    val = [
        tokenize_text(tb, old.decode(r["ids"], clean_up_tokenization_spaces=False))
        for r in raw("val")[rank::world]
    ]
    data = {}
    order = {}
    quota = {}
    pool = Path("single-pass-v1") / MODELS[1]
    manifest = json.loads((pool / "READY.json").read_text())
    for domain in set(CYCLE):
        data[domain] = np.memmap(
            pool / domain / "ids.bin", dtype="<i4", mode="r"
        ).reshape(-1, 512)
        order[domain] = np.load(pool / domain / "order.npy", mmap_mode="r")
        quota[domain] = BATCH * CYCLE.count(domain) // len(CYCLE)
        assert len(order[domain]) == manifest[domain]["count"] == STEPS * quota[domain]
    for idx in range(start, STEPS):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(idx, total=STEPS)
        local = []
        for domain in sorted(data):
            q = quota[domain]
            indices = order[domain][idx * q : (idx + 1) * q][rank::world]
            local.extend(data[domain][indices])
        assert len(local) * world == BATCH
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device="cuda")
        micro = 2
        for off in range(0, len(local), micro):
            ids = torch.tensor(
                np.stack(local[off : off + micro]), device="cuda", dtype=torch.long
            )
            loss = objective(a, b, m, cuts, ids, excluded) * len(ids) / len(local)
            loss.backward()
            total += loss.detach()
        for p in m.parameters():
            dist.all_reduce(p.grad)
            p.grad.div_(world)
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        step = idx + 1
        if step <= 8 or step % 16 == 0:
            dist.all_reduce(total)
            total /= world
            if rank == 0:
                print("train", step, total.item(), float(norm), flush=True)
        if step in (1, 16, 32, STEPS) or step % 64 == 0:
            with torch.no_grad():
                s = sum(objective(a, b, m, cuts, r, excluded).item() for r in val)
            counts = torch.tensor([s, len(val)], device="cuda", dtype=torch.float64)
            dist.all_reduce(counts)
            avg = (counts[0] / counts[1]).item()
            if rank == 0:
                print("val", step, avg, flush=True)
                if avg < best:
                    best = avg
                    atomic_save(
                        dict(step=step, mean=avg, bridge=m.state_dict()),
                        out / "best.pt",
                    )
                atomic_save(
                    dict(
                        step=step,
                        best=best,
                        config=config,
                        bridge=m.state_dict(),
                        optim=opt.state_dict(),
                    ),
                    latest,
                )
            dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
